#!/usr/bin/env python3
"""Unscaled regression probe with identical input, output, LSE and scratch addresses."""
import argparse
import ctypes as C
from pathlib import Path
import statistics

import torch

from common import environment, save, telemetry
from numeric_attention import STAGES, digest, pointer, stream, timed
from numeric_performance import library


def run(length, paths, rounds):
    torch.manual_seed(702026+length)
    packed = torch.randn(length, 3*56*128, device="cuda", dtype=torch.float16).float()
    norm = torch.ones(128, device="cuda", dtype=torch.bfloat16)
    angle = (torch.arange(length, device="cuda")[:, None]+1)*(torch.arange(48, device="cuda")[None, :]+1)*.0009765625
    rope = torch.stack((angle.cos(), -angle.sin(), angle.sin(), angle.cos()), -1).bfloat16()
    del angle
    out, lse = torch.empty(length, 56, 128, device="cuda"), torch.empty(56, length, device="cuda")
    admission = torch.empty(1, device="cuda", dtype=torch.int32)
    bindings = {}
    try:
        for name, path in paths.items():
            lib = library(path, 0)
            handle = lib.component_create_f32(length, length, 56, 56, 128, 0,
                *map(pointer, (packed, packed[:, 56*128:], packed[:, 2*56*128:], out, lse, admission, norm, rope)), 48, stream())
            if not handle:
                raise RuntimeError(lib.component_error().decode())
            events = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
            for event in events:
                event.record()
            bindings[name] = dict(lib=lib, handle=handle, size=lib.component_bytes(handle), events=events)
        scratch = torch.empty(max(b["size"] for b in bindings.values()), device="cuda", dtype=torch.uint8)
        def execute(name):
            b = bindings[name]
            code = b["lib"].component_run(b["handle"], pointer(scratch), b["size"], stream(),
                *[C.c_void_p(event.cuda_event) for event in b["events"][1:]])
            if code:
                raise RuntimeError(b["lib"].component_error().decode())
        reference = reference_lse = None
        record = dict(length=length, same_input_output_lse_scratch=True, results={})
        for name in bindings:
            execute(name)
            if int(admission.item()) != 0:
                raise RuntimeError("unscaled paired fixture rejected")
            if reference is None:
                reference, reference_lse = out.clone(), lse.clone()
                equal = bool(out.isfinite().all() and lse.isfinite().all())
            else:
                equal = bool(torch.equal(out.view(torch.int32), reference.view(torch.int32)) and
                             torch.equal(lse.view(torch.int32), reference_lse.view(torch.int32)))
            if not equal:
                raise RuntimeError("shared-address old/new output or LSE differs")
            record["results"][name] = dict(bit_exact=True, timing=[])
        del reference, reference_lse
        for turn in range(rounds):
            names = list(bindings)[::1 if turn % 2 == 0 else -1]
            for name in names:
                record["results"][name]["timing"].append(timed(lambda: execute(name), bindings[name]["events"], 3))
        for row in record["results"].values():
            row["median_ms"] = {stage: statistics.median(sample[stage] for timing in row["timing"] for sample in timing["samples"]) for stage in STAGES}
        record["new_over_old"] = record["results"]["new"]["median_ms"]["total_ms"]/record["results"]["old"]["median_ms"]["total_ms"]
        record["gpu_after"] = telemetry()
        return record
    finally:
        torch.cuda.synchronize()
        for b in bindings.values():
            b["lib"].component_destroy(b["handle"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=int, nargs="+", default=[30801, 75626])
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 4 or any(length <= 0 for length in args.lengths):
        raise ValueError("positive lengths and at least four alternating rounds required")
    paths = dict(old=Path("build-volta-scaling/libcomponent-baseline.so"), new=Path("build-volta-scaling/libcomponent-heads.so"))
    report = dict(environment=environment(), binary_sha256={name: digest(path) for name, path in paths.items()},
        scope="same existing seeded half-lattice FP32 Norm/RoPE synthetic regression fixture; not real activation or model speed",
        independent_oracle="existing per-shape FP64 synthetic qualification; this probe adds whole-output/LSE bit equality and shared-address timings",
        warmup=1, repeats=3, alternating_rounds=args.rounds, results=[])
    for length in args.lengths:
        report["results"].append(run(length, paths, args.rounds))
        save(args.output, report)
        print(length, report["results"][-1]["new_over_old"], flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    with torch.inference_mode():
        main()
