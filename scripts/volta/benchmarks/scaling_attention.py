#!/usr/bin/env python3
"""Paired full-length native scaling variants on hash-verified public QKV."""
import argparse
import ctypes as C
import json
from pathlib import Path
import statistics

import torch

from common import environment, save, stats, telemetry
from compare_phase2c import finite_all
from numeric_attention import (STAGES, checked, compare_heads, digest, library,
                               pointer, stream, timed)


def captures(root, blocks=None):
    records = [json.loads(line) for line in (root / "statistics.jsonl").read_text().splitlines()]
    records = [r for r in records if r["boundary"] == "post_norm_rope"]
    old = json.loads(Path("docs/volta/benchmarks/phase-2c.2-attention.json").read_text())
    expected = {(r["step"], r["block"]): r["source"] for r in old["full"]}
    if len(records) != 9 or {(r["step"], r["block"]) for r in records} != set(expected):
        raise ValueError("requires the original nine public full-head captures")
    for record in records:
        if blocks is not None and record["block"] not in blocks:
            continue
        tensors = []
        for name in ("q", "k", "v"):
            source = record["tensors"][name]
            path = root / source["file"]
            if source["sha256"] != expected[record["step"], record["block"]]["tensors"][name]["sha256"] or digest(path) != source["sha256"]:
                raise ValueError("capture hash differs from Phase2C.2")
            tensors.append(torch.load(path, weights_only=True, map_location="cuda"))
        yield record, tensors


def distribution(tensor, shared_scale=False):
    rows, heads, _ = tensor.shape
    output = []
    for head in range(heads):
        values = tensor[:, head]
        peaks = values.abs().amax(-1)
        shifts = torch.where((peaks > 32) | ((peaks > 0) & (peaks < 2**-10)),
                             torch.frexp(peaks)[1] - 5, 0)
        if shared_scale:
            peak = peaks.max()
            shift = torch.where((peak > 32) | ((peak > 0) & (peak < 2**-10)), torch.frexp(peak)[1] - 5, 0)
            shifts = shift.expand(rows)
        half = torch.ldexp(values, -shifts[:, None]).half()
        direct = values.half()
        histogram = lambda x: {str(int(k)): int(n) for k, n in zip(*torch.unique(x, return_counts=True))}
        padded = torch.nn.functional.pad(shifts, (0, (-rows) % 64))
        tile = (padded.reshape(-1, 64) != 0).any(-1)
        output.append(dict(head=head, full_rows=rows, full_peak=float(peaks.max()),
            peak_min=float(peaks.min()), exponent_histogram=histogram(shifts),
            scaled_rows=int((shifts != 0).sum()), scaled_query_tiles=int(tile.sum()),
            scaled_half_nonfinite=int((~torch.isfinite(half)).sum()),
            scaled_half_zero_loss=int(((half == 0) & (values != 0)).sum()),
            direct_half_nonfinite=int((~torch.isfinite(direct)).sum()),
            direct_half_zero_loss=int(((direct == 0) & (values != 0)).sum()),
            direct_half_subnormals=int(((direct.abs() > 0) & (direct.abs() < 2**-14)).sum())))
    return output


class Native:
    def __init__(self, path, packed, out, lse, status, warnings, policy=0):
        self.lib = library(path)
        self.events = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
        for event in self.events:
            event.record()
        rows, heads, dim = out.shape
        self.handle = self.lib.component_create_numeric_f32(rows, rows, heads,
            *map(pointer, (packed, packed[:, heads*dim:], packed[:, 2*heads*dim:], out, lse, status, warnings)), policy, stream())
        if not self.handle:
            raise RuntimeError(self.lib.component_error().decode())
        self.size = self.lib.component_bytes(self.handle)
        self.scratch = torch.empty(self.size, dtype=torch.uint8, device="cuda")

    def run(self):
        checked(self.lib, self.lib.component_run(self.handle, pointer(self.scratch), self.size, stream(),
            *[C.c_void_p(e.cuda_event) for e in self.events[1:]]))

    def close(self):
        torch.cuda.synchronize()
        self.lib.component_destroy(self.handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path, default=Path("build-volta-numeric/activation"))
    parser.add_argument("--variant", action="append", required=True, help="name=library")
    parser.add_argument("--oracle", nargs="*", default=[])
    parser.add_argument("--policies", nargs="*", default=[])
    parser.add_argument("--bit-reference")
    parser.add_argument("--bit-exact", nargs="*", default=[])
    parser.add_argument("--distribution", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    variants = dict(item.split("=", 1) for item in args.variant)
    if len(variants) != len(args.variant) or not set(args.oracle) <= variants.keys():
        raise ValueError("duplicate variant or unknown oracle variant")
    if args.bit_exact and (args.bit_reference != next(iter(variants)) or not set(args.bit_exact) <= variants.keys()):
        raise ValueError("bit reference must be the first variant and comparisons must exist")
    report = dict(environment=environment(),
        scope="same original FP32 post Norm/RoPE QKV, full L30801/H56/D128; cost and qualification reported separately",
        protocol=dict(warmup_per_round=1, rounds=2, repeats=args.repeats, alternating_order=True,
                      common_input_output_addresses=True, clocks_fixed=False),
        binary_sha256={name: digest(path) for name, path in variants.items()}, results=[])
    for source, tensors in captures(args.captures):
        q, k, v = tensors
        rows, heads, dim = q.shape
        packed = torch.cat([x.reshape(rows, -1) for x in tensors], -1)
        out, lse = torch.empty_like(q), torch.empty(heads, rows, device="cuda")
        status = torch.empty(1, dtype=torch.int32, device="cuda")
        warnings = torch.empty_like(status)
        entry = dict(step=source["step"], block=source["block"], source=source, variants={})
        reference_output = reference_lse = None
        if args.distribution:
            entry["distribution"] = {name: distribution(x, name == "v") for name, x in zip(("q", "k", "v"), tensors)}
        for turn in range(2):
            for name in list(variants)[::1 if turn == 0 else -1]:
                native = Native(variants[name], packed, out, lse, status, warnings)
                try:
                    native.run()
                    row = entry["variants"].setdefault(name, dict(timing=[]))
                    row.update(admission=int(status.item()), warnings=int(warnings.item()),
                        finite_all=finite_all(out) and finite_all(lse), workspace_bytes=native.size)
                    if row["admission"] or not row["finite_all"]:
                        raise RuntimeError(f"{name}: nonfinite or failed native invocation")
                    if turn == 0 and name == args.bit_reference:
                        reference_output, reference_lse = out.clone(), lse.clone()
                    if turn == 0 and name in args.bit_exact:
                        row["bit_exact_reference"] = bool(torch.equal(out.view(torch.int32), reference_output.view(torch.int32)) and
                                                          torch.equal(lse.view(torch.int32), reference_lse.view(torch.int32)))
                        if not row["bit_exact_reference"]:
                            raise RuntimeError("dispatch refactor changed output/LSE bits")
                    row["timing"].append(timed(native.run, native.events, args.repeats))
                    if turn == 0 and name in args.oracle:
                        row["oracle"] = compare_heads(native.lib, q, k, v, out, lse, native.scratch, 0, source["segments"], False)
                    if turn == 0 and name in args.policies:
                        previous, previous_lse = out.clone(), lse.clone()
                        row["policies"] = {}
                        for label, policy in (("diagnostic", 2), ("strict", 1)):
                            probe = Native(variants[name], packed, out, lse, status, warnings, policy)
                            try:
                                probe.run()
                                code, warning = int(status.item()), int(warnings.item())
                                row["policies"][label] = dict(admission=code, warnings=warning,
                                    workspace_bytes=probe.size,
                                    output_poisoned=bool(out.isnan().all()), lse_poisoned=bool(lse.isnan().all()),
                                    bit_exact_normal=bool(torch.equal(out.view(torch.int32), previous.view(torch.int32)) and
                                                          torch.equal(lse.view(torch.int32), previous_lse.view(torch.int32))))
                            finally:
                                probe.close()
                            del probe
                        del previous, previous_lse
                        native.run()
                    torch.cuda.reset_peak_memory_stats()
                    before = torch.cuda.memory_allocated()
                    native.run()
                    torch.cuda.synchronize()
                    row["allocator"] = dict(allocated_bytes=before, reserved_bytes=torch.cuda.memory_reserved(),
                        incremental_execute_peak_bytes=torch.cuda.max_memory_allocated()-before)
                finally:
                    native.close()
                del native
        for row in entry["variants"].values():
            row["stages_ms"] = {stage: stats([sample[stage] for timing in row["timing"] for sample in timing["samples"]]) for stage in STAGES}
            row["attention_variance_ms2"] = statistics.pvariance(sample["attention_ms"] for timing in row["timing"] for sample in timing["samples"])
        entry["telemetry_after"] = telemetry()
        report["results"].append(entry)
        save(args.output, report)
        print(source["step"], source["block"], {name: round(row["stages_ms"]["total_ms"]["median"], 3) for name, row in entry["variants"].items()}, flush=True)
        del tensors, q, k, v, packed, out, lse, status, warnings, reference_output, reference_lse
        torch.cuda.empty_cache()
    report["completed_nine"] = len(report["results"]) == 9
    save(args.output, report)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
