#!/usr/bin/env python3
"""Prefrozen BF16-QKV comparison on the nine full public activation captures."""
import argparse
from contextlib import contextmanager
import ctypes as C
import datetime
import hashlib
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from common import environment, save, stats, telemetry
from compare_gemm import metrics
from numeric_attention import checked, criterion, digest, library, pointer, reference, stream


CONTRACT = dict(version="bf16-qkv-comparison-v1", relative=.004, near_zero_absolute=1e-6,
    raw_absolute=.004, prepared_absolute=.002,
    reference="R=FP64 attention(raw FP32 Q/K/V), B=FP64 attention(BF16-RNE Q/K/V); no P/output rounding in B",
    groups="each complete sampled head and each selected query row separately",
    l2="norm(N-R)<=max(.004*norm(R),norm(B-R)) OR maxabs(N-R)<=1e-6",
    absolute="maxabs(N-R)<=max(.004*max(1,Vpeak_head),maxabs(B-R))",
    lse="unchanged raw: abs(N_lse-R_lse)<=.005+.002*abs(R_lse)",
    prepared="unchanged numeric_attention.criterion(prepared=True), mandatory for every head/row",
    historical="all old raw .004 failures remain separately reported; this is a new fork-owned comparison tier, not an upstream threshold or mathematical floor")


def compare(actual, raw, bf16, lse, raw_lse, peak):
    native_error = actual.double() - raw
    baseline_error = bf16 - raw
    finite = bool(torch.isfinite(actual).all() and torch.isfinite(raw).all() and torch.isfinite(bf16).all())
    row_n = native_error.norm(dim=-1)
    row_b = baseline_error.norm(dim=-1)
    row_r = raw.norm(dim=-1)
    row_abs = native_error.abs().amax(-1)
    row_b_abs = baseline_error.abs().amax(-1)
    row_l2_bar = torch.maximum(CONTRACT["relative"] * row_r, row_b)
    row_abs_bar = row_b_abs.clamp_min(CONTRACT["raw_absolute"] * max(1., peak))
    rows_pass = ((row_n <= row_l2_bar) | (row_abs <= CONTRACT["near_zero_absolute"])) & (row_abs <= row_abs_bar)
    n, b, r = float(native_error.norm()), float(baseline_error.norm()), float(raw.norm())
    absolute = float(native_error.abs().max())
    absolute_bar = max(CONTRACT["raw_absolute"] * max(1., peak), float(baseline_error.abs().max()))
    head_pass = (n <= max(CONTRACT["relative"] * r, b) or absolute <= CONTRACT["near_zero_absolute"]) and absolute <= absolute_bar
    lse_error = (lse.double() - raw_lse).abs()
    lse_pass = bool((lse_error <= .005 + .002 * raw_lse.abs()).all())
    return dict(passed=finite and head_pass and bool(rows_pass.all()) and lse_pass,
        finite=finite, head_passed=head_pass, lse_passed=lse_pass,
        native_l2_error=n, bf16_qkv_l2_error=b, l2_bar=max(CONTRACT["relative"] * r, b),
        native_to_bf16_l2_ratio=n/b if b else None,
        native_relative_l2=n/max(r, 1e-300), bf16_qkv_relative_l2=b/max(r, 1e-300),
        native_max_abs=absolute, bf16_qkv_max_abs=float(baseline_error.abs().max()), absolute_bar=absolute_bar,
        rows_passed=rows_pass.tolist(), failing_row_indices=(~rows_pass).nonzero().flatten().tolist(),
        row_native_l2_error=row_n.tolist(), row_bf16_qkv_l2_error=row_b.tolist(), row_l2_bar=row_l2_bar.tolist(),
        row_native_relative_l2=(row_n/row_r.clamp_min(1e-300)).tolist(),
        row_bf16_qkv_relative_l2=(row_b/row_r.clamp_min(1e-300)).tolist(),
        row_native_max_abs=row_abs.tolist(), row_bf16_qkv_max_abs=row_b_abs.tolist(), row_absolute_bar=row_abs_bar.tolist(),
        lse_max_abs=float(lse_error.max()))


def scan(value):
    nan = inf = 0
    for start in range(0, len(value), 512):
        part = value[start:start+512]
        nan += int(part.isnan().sum())
        inf += int(part.isinf().sum())
    return dict(elements=value.numel(), nan=nan, inf=inf, finite=nan == 0 and inf == 0)


@contextmanager
def native_output(lib, q, k, v):
    length, heads, dim = q.shape
    packed = torch.cat((q.reshape(length, -1), k.reshape(length, -1), v.reshape(length, -1)), -1)
    out = torch.empty_like(q)
    lse = torch.empty(heads, length, device=q.device)
    status = torch.empty(1, dtype=torch.int32, device=q.device)
    warnings = torch.empty_like(status)
    handle = lib.component_create_numeric_f32(length, length, heads,
        *map(pointer, (packed, packed[:, heads*dim:], packed[:, 2*heads*dim:], out, lse, status, warnings)), 0, stream())
    if not handle:
        raise RuntimeError(lib.component_error().decode())
    try:
        size = lib.component_bytes(handle)
        scratch = torch.empty(size, dtype=torch.uint8, device=q.device)
        checked(lib, lib.component_run(handle, pointer(scratch), size, stream(), None, None, None, None))
        code, warning = int(status.item()), int(warnings.item())
        yield dict(out=out, lse=lse, scratch=scratch, admission=code, warnings=warning,
            finite_output=scan(out), finite_lse=scan(lse), workspace_bytes=size)
    finally:
        torch.cuda.synchronize()
        lib.component_destroy(handle)


def fp32_sdpa(q, k, v, repeats):
    operands = [x.transpose(0, 1).unsqueeze(0) for x in (q, k, v)]
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    samples, output = [], None
    for turn in range(repeats+1):
        output = None
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        reserved = torch.cuda.memory_reserved()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        events[0].record()
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            output = F.scaled_dot_product_attention(*operands, dropout_p=0., is_causal=False,
                scale=float(torch.tensor(1/128**.5, dtype=torch.float32)))
        events[1].record()
        events[1].synchronize()
        peak = torch.cuda.max_memory_allocated()
        samples.append(dict(event_ms=events[0].elapsed_time(events[1]), wall_ms=1000*(time.perf_counter()-started),
            allocated_before_bytes=before, reserved_before_bytes=reserved, incremental_peak_allocated_bytes=peak-before,
            output_bytes=output.numel()*output.element_size(),
            temporary_peak_above_output_bytes=max(0, peak-before-output.numel()*output.element_size())))
    result = dict(backend="PyTorch2.10 EFFICIENT_ATTENTION only; FP32 QKV/output", dtype=str(output.dtype),
        shape=list(output.shape), stream=stream(), finite_output=scan(output[0].transpose(0, 1)),
        first_invocation=samples[0], warm_samples=samples[1:],
        warm_event_ms=stats([s["event_ms"] for s in samples[1:]]), warm_wall_ms=stats([s["wall_ms"] for s in samples[1:]]),
        peak_scope="Torch allocator incremental peak includes output and transient workspace; context/reserved bytes are separate",
        production_fallback_implemented=False, production_graph_and_lease="not implemented or validated; same current Torch stream only",
        heads=[])
    return output, result


def evaluate_heads(lib, q, k, v, native, previous, sdpa):
    length, heads, dim = q.shape
    pq, pk, pv = [torch.empty(length, dim, device=q.device, dtype=torch.float16) for _ in range(3)]
    qe, ke = [torch.empty(length, device=q.device, dtype=torch.int32) for _ in range(2)]
    ve, scaled = [torch.empty(1, device=q.device, dtype=torch.int32) for _ in range(2)]
    results = []
    for head in range(heads):
        old = previous["policies"]["normal"]["heads"][head]
        rows = old["rows"]
        raw, raw_lse = reference(q[:, head], k[:, head], v[:, head], rows)
        bf16, bf16_lse = reference(*(x[:, head].bfloat16().double() for x in (q, k, v)), rows)
        if not bool(bf16.isfinite().all() and bf16_lse.isfinite().all()):
            raise RuntimeError("BF16 QKV comparison reference became nonfinite")
        checked(lib, lib.component_prepared_head(length, length, heads, 0, head,
            pointer(native["scratch"]), native["workspace_bytes"], *map(pointer, (pq, pk, pv, qe, ke, ve, scaled)), stream()))
        prepared, prepared_lse = reference(torch.ldexp(pq.double(), qe[:, None]), torch.ldexp(pk.double(), ke[:, None]),
            torch.ldexp(pv.double(), ve[0]), rows)
        actual, logs = native["out"][rows, head], native["lse"][head, rows]
        peak = float(v[:, head].abs().max())
        raw_strict = criterion(actual, raw, logs, raw_lse, peak)
        kernel = criterion(actual, prepared, logs, prepared_lse, peak, True)
        kernel.update(reference_lse=prepared_lse.tolist(), actual_lse=logs.double().tolist(),
            lse_row_bar=(.0001+2**-20*prepared_lse.abs()).tolist())
        comparison = compare(actual, raw, bf16, logs, raw_lse, peak)
        results.append(dict(head=head, rows=rows, groups=old["groups"], v_peak=peak,
            previous_raw_strict_passed=old["raw"]["passed"], raw_strict=raw_strict, prepared_kernel=kernel,
            bf16_qkv_comparison=comparison, bf16_qkv_error=metrics(bf16, raw),
            bf16_qkv_lse_max_abs=float((bf16_lse-raw_lse).abs().max()),
            passed=kernel["passed"] and comparison["passed"]))
        if sdpa is not None:
            output, report = sdpa
            got = output[0, head, rows]
            error = metrics(got, raw)
            report["heads"].append(dict(head=head, rows=rows, error=error,
                row_relative_l2=((got.double()-raw).norm(dim=-1)/raw.norm(dim=-1).clamp_min(1e-300)).tolist(),
                row_max_abs=(got.double()-raw).abs().amax(-1).tolist(),
                output_bar_passed=bool((((got.double()-raw).norm(dim=-1) <= .004*raw.norm(dim=-1)) |
                    ((got.double()-raw).abs().amax(-1) <= 1e-6)).all()) and error["finite"] and
                    (error["relative_l2"] <= .004 or error["max_abs"] <= 1e-6) and error["max_abs"] <= .004*max(1., peak)))
    return results


def evaluate_case(lib, case, args):
    tensors = []
    for key in ("q", "k", "v"):
        record = case["source"]["tensors"][key]
        path = args.full/record["file"]
        if digest(path) != record["sha256"]:
            raise ValueError("captured tensor hash mismatch")
        tensor = torch.load(path, weights_only=True, map_location="cuda")
        if tensor.dtype != torch.float32 or list(tensor.shape) != record["shape"] or tuple(tensor.shape[1:]) != (56, 128):
            raise ValueError("requires actual full FP32 post Norm/RoPE capture")
        tensors.append(tensor)
    q, k, v = tensors
    if q.shape != k.shape or q.shape != v.shape:
        raise ValueError("requires same full Q/K/V extent")
    with native_output(lib, q, k, v) as native:
        admitted = native["admission"] == 0 and native["warnings"] == 0 and native["finite_output"]["finite"] and native["finite_lse"]["finite"]
        if not admitted:
            raise RuntimeError("normal native hard failure; no comparison acceptance")
        before_gpu = telemetry()
        sdpa = fp32_sdpa(q, k, v, args.repeats) if case["block"] == 49 else None
        heads = evaluate_heads(lib, q, k, v, native, case, sdpa)
        result = dict(step=case["step"], block=case["block"], source=case["source"], admission=native["admission"],
            warnings=native["warnings"], native_full_output=native["finite_output"], native_full_lse=native["finite_lse"],
            workspace_bytes=native["workspace_bytes"], raw_strict_passed=all(h["raw_strict"]["passed"] for h in heads),
            previous_raw_strict_passed=all(h["previous_raw_strict_passed"] for h in heads),
            prepared_kernel_passed=all(h["prepared_kernel"]["passed"] for h in heads),
            comparison_passed=all(h["passed"] for h in heads), heads=heads,
            fp32_sdpa=sdpa[1] if sdpa else None, gpu_before=before_gpu, gpu_after=telemetry())
        if sdpa:
            result["fp32_sdpa"].update(max_head_relative_l2=max(h["error"]["relative_l2"] for h in sdpa[1]["heads"]),
                max_abs=max(h["error"]["max_abs"] for h in sdpa[1]["heads"]),
                output_bar_passed=sdpa[1]["finite_output"]["finite"] and all(h["output_bar_passed"] for h in sdpa[1]["heads"]),
                lse_scope="functional SDPA does not expose LSE; output only compared to independent FP64")
        return result


def freeze(args, previous):
    selection = [(case["step"], case["block"], [(h["head"], h["rows"]) for h in case["policies"]["normal"]["heads"]])
                 for case in previous["full"]]
    frozen = dict(contract=CONTRACT, script_sha256=digest(Path(__file__)),
        oracle_source_sha256=digest(Path(__file__).with_name("numeric_attention.py")),
        binary_sha256=digest(args.build/"libcomponent.so"), previous_raw_report_sha256=digest(args.previous),
        capture_manifest_sha256=digest(args.full/"statistics.jsonl"),
        repeats=args.repeats, fp32_sdpa_cases=[[step, 49] for step in (0, 3, 7)],
        selection_sha256=hashlib.sha256(json.dumps(selection, separators=(",", ":")).encode()).hexdigest())
    path = args.output.with_suffix(".contract.json")
    if path.exists():
        existing = json.loads(path.read_text())
        if existing["frozen"] != frozen:
            raise ValueError("prefrozen experiment changed; use a new output path and retain previous evidence")
    else:
        save(path, dict(utc_frozen=datetime.datetime.now(datetime.timezone.utc).isoformat(), frozen=frozen))
    return path, frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=Path("build-volta-numeric"))
    parser.add_argument("--full", type=Path, default=Path("build-volta-numeric/activation"))
    parser.add_argument("--previous", type=Path, default=Path("build-volta-numeric/results/attention-real.json"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("requires positive repeats")
    previous = json.loads(args.previous.read_text())
    cases = previous["full"]
    if len(cases) != 9 or {(c["step"], c["block"]) for c in cases} != {(s, b) for s in (0, 3, 7) for b in (0, 24, 49)}:
        raise ValueError("requires exact nine full captures")
    if previous["capture_manifest_sha256"] != digest(args.full/"statistics.jsonl"):
        raise ValueError("capture manifest changed since original strict experiment")
    for case in cases:
        normal = case["policies"]["normal"]
        if normal["admission"] or not normal["finite_all"] or len(normal["heads"]) != 56:
            raise ValueError("original native admission, finite scan or head coverage failed")
        if [h["head"] for h in normal["heads"]] != list(range(56)):
            raise ValueError("incomplete head ordering")
    contract_path, frozen = freeze(args, previous)
    report = dict(status="running", contract_file=str(contract_path), contract_sha256=digest(contract_path), frozen=frozen,
        environment=environment(), scope="new fork-owned BF16 comparison tier after preserved raw-strict failures; component only; no generation-quality claim",
        native_fallback_implemented=False, results=[])
    save(args.output, report)
    lib = library(args.build/"libcomponent.so")
    try:
        for case in cases:
            result = evaluate_case(lib, case, args)
            report["results"].append(result)
            save(args.output, report)
            print(case["step"], case["block"], result["raw_strict_passed"], result["comparison_passed"], flush=True)
            torch.cuda.empty_cache()
        paths = {"binary_sha256": args.build/"libcomponent.so", "script_sha256": Path(__file__),
            "oracle_source_sha256": Path(__file__).with_name("numeric_attention.py"),
            "previous_raw_report_sha256": args.previous, "capture_manifest_sha256": args.full/"statistics.jsonl"}
        if any(frozen[key] != digest(path) for key, path in paths.items()):
            raise RuntimeError("binary, sources or original capture evidence changed during run")
        report.update(status="passed" if all(r["comparison_passed"] for r in report["results"]) else "comparison_failed",
            raw_strict_passed=sum(r["raw_strict_passed"] for r in report["results"]),
            raw_strict_failed=sum(not r["raw_strict_passed"] for r in report["results"]),
            comparison_passed=sum(r["comparison_passed"] for r in report["results"]),
            comparison_failed=sum(not r["comparison_passed"] for r in report["results"]),
            prepared_kernel_passed=sum(r["prepared_kernel_passed"] for r in report["results"]),
            raw_strict_head_failures=sum(not h["raw_strict"]["passed"] for r in report["results"] for h in r["heads"]),
            raw_strict_relative_row_failures=sum(len(h["raw_strict"]["failing_rows"]) for r in report["results"] for h in r["heads"]),
            comparison_head_failures=sum(not h["bf16_qkv_comparison"]["passed"] for r in report["results"] for h in r["heads"]),
            comparison_row_failures=sum(len(h["bf16_qkv_comparison"]["failing_row_indices"]) for r in report["results"] for h in r["heads"]))
        save(args.output, report)
    except Exception as error:
        report.update(status="failed", failure=str(error))
        save(args.output, report)
        raise
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
