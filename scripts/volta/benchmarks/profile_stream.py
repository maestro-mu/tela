#!/usr/bin/env python3
"""CUPTI timeline of the unchanged native schedule through its existing main ABI."""

import argparse
import ctypes as C
import json
from pathlib import Path

import torch
from streaming import digest


def union(intervals):
    result = []
    for begin, end in sorted(intervals):
        if result and begin <= result[-1][1]:
            result[-1][1] = max(end, result[-1][1])
        else:
            result.append([begin, end])
    return result


def covered(intervals, spans):
    total = 0
    for begin, end in intervals:
        total += sum(max(0, min(end, b) - max(begin, a)) for a, b in spans)
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--build", type=Path, default=Path("build-volta-integration"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pinned", type=int, default=1)
    parser.add_argument("--slots", type=int, default=2)
    parser.add_argument("--representative", action="store_true")
    args = parser.parse_args()
    lib = C.CDLL(str(args.build / "libstream.so"))
    lib.main.argtypes = [C.c_int, C.POINTER(C.c_char_p)]
    command = ["tela-volta-stream", args.model, str(args.build / "input-30801-f32.bin"), "30801", "47", str(args.slots),
               str(args.pinned), "1", "1", "0" if args.representative else "4", "0"]
    argv = (C.c_char_p * len(command))(*(s.encode() for s in command))
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as profile:
        if lib.main(len(command), argv):
            raise RuntimeError("native schedule failed under CUPTI")
    trace = args.output.with_suffix(".trace.json")
    profile.export_chrome_trace(str(trace))
    events = json.loads(trace.read_text())["traceEvents"]
    kernels = [e for e in events if e.get("cat") == "kernel"]
    if not kernels:
        raise RuntimeError("CUPTI did not record native GPU kernels")
    native = [e for e in kernels if "h3::" in e.get("name", "") or "_ZN2h3" in e.get("name", "")]
    if not native:
        raise RuntimeError("CUPTI did not identify the native warm kernels")
    cutoff = min(e["ts"] for e in native)
    copies = [e for e in events if e.get("cat") == "gpu_memcpy" and "HtoD" in e.get("name", "") and e["ts"] > cutoff]
    if not copies:
        raise RuntimeError("CUPTI did not record steady native H2D")
    spans = union([(e["ts"], e["ts"] + e["dur"]) for e in kernels])
    dma = union([(e["ts"], e["ts"] + e["dur"]) for e in copies])
    copy_us = sum(b - a for a, b in dma)
    overlapping = covered(dma, spans)
    runtime = [e for e in events if e.get("cat") == "cuda_runtime" and "MemcpyAsync" in e.get("name", "")]
    correlations = {e.get("args", {}).get("correlation") for e in copies} - {None}
    steady_runtime = [e for e in runtime if e.get("args", {}).get("correlation") in correlations]
    copied_bytes = sum(int(e.get("args", {}).get("bytes", 0)) for e in copies)
    result = dict(command=command, trace_bytes=trace.stat().st_size, kernel_count=len(kernels), steady_h2d_count=len(copies),
        steady_h2d_ms=copy_us / 1000, h2d_overlapping_actual_kernel_ms=overlapping / 1000,
        h2d_no_kernel_ms=(copy_us - overlapping) / 1000, h2d_overlap_fraction=overlapping / copy_us,
        all_memcpy_async_cpu_ms=sum(e["dur"] for e in runtime) / 1000,
        steady_h2d_api_cpu_ms=sum(e["dur"] for e in steady_runtime) / 1000 if correlations else None,
        actual_h2d_bytes=copied_bytes, actual_h2d_gbs=copied_bytes / (copy_us * 1000) if copied_bytes else None,
        library_sha256=digest(args.build / "libstream.so"), model_sha256=digest(args.model), trace_sha256=digest(trace),
        scope="actual CUPTI GPU-copy/kernel interval intersection; initial H2D excluded before first warm kernel; host API durations include initial load; no full DiT/trajectory claim")
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
