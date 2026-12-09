#!/usr/bin/env python3
"""FP16-input/FP32-output cuBLASLt, INT8-code oracle, real sequential chunk timings."""

import argparse
import ctypes as C
import hashlib
from pathlib import Path
import numpy as np

import torch

from common import environment, errors, measure, prepare_gpu, save, telemetry
from native import library, Plan

MATRICES = dict(qkv=(21504, 5376), out=(5376, 7168), fc1=(28672, 5376), fc2=(5376, 14336))


def oracle(lib, workspace, include_production=True):
    results = []
    shapes = [(17, 31, k) for k in [127, 1024, 5376, 7168, 14336]]
    if include_production:
        shapes += [(128, n, k) for n, k in MATRICES.values()]
    for m, n, k in shapes:
        xr = list(range(m)) if n == 31 else sorted({0, m // 2, m - 1})
        wr = list(range(n)) if n == 31 else sorted({0, n // 2, n - 1})
        for kind in ["random_codes", "extreme", "zero", "cancellation"]:
            x = torch.randint(-127, 128, (m, k), device="cuda").half()
            w = torch.randint(-127, 128, (n, k), device="cuda").half()
            if kind == "extreme":
                x.fill_(127); w.fill_(127)
            elif kind == "zero":
                x.zero_()
            elif kind == "cancellation":
                x.fill_(127); w.fill_(127); w[:, 1::2] = -127
            y = torch.empty(m, n, device="cuda", dtype=torch.float32)
            # INT32 CPU matmul cannot overflow: K*127*127 <= 231225344 < 2^31.
            exact = x[xr].cpu().numpy().astype(np.int32) @ w[wr].cpu().numpy().astype(np.int32).T
            reference = torch.from_numpy(exact).to(device="cuda", dtype=torch.float64)
            with Plan(lib, m, n, k, k) as plan:
                algorithm = plan.algorithm
                plan.run(x, w, y, workspace)
                torch.cuda.synchronize()
            full_error = errors(y[xr][:, wr], reference)
            split = torch.zeros_like(reference)
            split_fp32 = torch.zeros_like(reference, dtype=torch.float32)
            for offset in range(0, k, 1024):
                inner = min(1024, k - offset)
                with Plan(lib, m, n, inner, k) as plan:
                    plan.run(x[:, offset:], w[:, offset:], y, workspace)
                    torch.cuda.synchronize()
                split += y[xr][:, wr].double()
                split_fp32 += y[xr][:, wr]
            results.append(dict(m=m, n=n, k=k, kind=kind, algorithm=algorithm, sampled=n != 31, full=full_error,
                                split1024_fp64_sum=errors(split, reference),
                                split1024_fp32_sum=errors(split_fp32, reference),
                                full_bit_exact=full_error["max_abs"] == 0,
                                full_probe_tolerance_pass=full_error["max_abs"] <= 64 and full_error["relative_l2"] <= 2e-6))
    return results


def benchmark(lib, workspace, rows, n, k, k_chunk=0, profile=True):
    x = torch.randn(rows, k, device="cuda", dtype=torch.float16) * .1
    w = torch.randn(n, k, device="cuda", dtype=torch.float16) * .1
    chunk = min(2048, rows)
    y = torch.empty(chunk, n, device="cuda", dtype=torch.float32)
    partial = torch.empty_like(y) if k_chunk else y
    inner_chunk = min(k, k_chunk) if k_chunk else k
    sizes = {chunk, rows % chunk} - {0}
    inners = {inner_chunk, k % inner_chunk} - {0}
    plans = {}
    try:
        for size in sizes:
            for inner in inners:
                plans[size, inner] = Plan(lib, size, n, inner, k)
        def run_chunk(offset):
            size = min(chunk, rows - offset)
            if k_chunk:
                y[:size].zero_()
            for start in range(0, k, inner_chunk):
                inner = min(inner_chunk, k - start)
                plans[size, inner].run(x[offset:offset + size, start:], w[:, start:], partial[:size], workspace)
                if k_chunk:
                    y[:size].add_(partial[:size])
        def run():
            for offset in range(0, rows, chunk):
                run_chunk(offset)
            return y
        repeats, warmup = (30, 10) if rows <= 2048 else (5, 3)
        result = measure(run, warmup, repeats)
        kernels = []
        if profile:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                   torch.profiler.ProfilerActivity.CUDA]) as prof:
                run()
                torch.cuda.synchronize()
            kernels = [e.key for e in prof.key_averages() if "gemm" in e.key.lower()]
        # Sample first, middle, last chunks and row/column boundaries, retaining all K.
        wr = sorted({0, n // 2, n - 1})
        checks = []
        offsets = sorted({0, ((rows - 1) // chunk // 2) * chunk, (rows - 1) // chunk * chunk})
        for offset in offsets:
            size = min(chunk, rows - offset)
            xr = sorted({0, size // 2, size - 1})
            run_chunk(offset)
            ref = x[offset:offset + size][xr].double() @ w[wr].double().T
            checks.append(dict(offset=offset, **errors(y[xr][:, wr], ref)))
        error = dict(finite=all(c["finite"] for c in checks), max_abs=max(c["max_abs"] for c in checks),
                     relative_l2=max(c["relative_l2"] for c in checks))
        rate = 2 * rows * n * k / (result["event_ms"]["median"] / 1000) / 1e12
        result.update(m=rows, n=n, k=k, chunk_rows=chunk, tail_rows=rows % chunk, k_chunk=k_chunk,
                      algorithms={str(size): plan.algorithm for size, plan in plans.items()},
                      tflops=rate, peak_fraction=rate / 112, error=error,
                      passed=error["finite"] and error["max_abs"] <= .003 and error["relative_l2"] <= .002,
                      kernels=kernels, sampled_chunks=checks, telemetry_after=telemetry())
        return result
    finally:
        for plan in plans.values():
            plan.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", default="build-volta-probe/libprobe.so")
    parser.add_argument("--output", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--rows", nargs="+", type=int, default=[1, 128, 2048, 31222, 34878, 75626, 30801, 34457])
    parser.add_argument("--k-chunk", type=int, default=0)
    args = parser.parse_args()
    if args.k_chunk < 0 or any(rows <= 0 for rows in args.rows):
        parser.error("positive rows and nonnegative k-chunk required")
    prepare_gpu()
    torch.manual_seed(702026)
    lib = library(args.library)
    workspace = torch.empty(32 * 1024**2, device="cuda", dtype=torch.uint8)
    foundation = (C.c_int * 8)()
    device_result = torch.empty(1, device="cuda", dtype=torch.int32)
    if lib.volta_foundation(device_result.data_ptr(), foundation):
        raise RuntimeError(lib.volta_error().decode())
    output = dict(environment=environment(),
                  library_sha256=hashlib.sha256(Path(args.library).read_bytes()).hexdigest(),
                  foundation=dict(zip(["vmm", "smem_default_bytes", "smem_optin_bytes", "vmm_granularity_bytes", "cublaslt_version", "runtime_version", "compiled_cudart_version", "driver_api_version"], foundation)),
                  tolerance=dict(random_fp16_max_abs=.003, random_fp16_relative_l2=.002,
                                 int8_max_abs=64, int8_relative_l2=2e-6,
                                 compatibility_bit_exact="separate stricter gate; probe tolerance does not establish code-dot compatibility"),
                  layout="X row-major MxK, W row-major NxK, C row-major MxN; transA=N transB=T; FP16 X/W FP32 accumulate/output; beta=0",
                  workspace_bytes=workspace.numel(), oracle=oracle(lib, workspace, not args.smoke), results=[])
    save(args.output, output)
    matrices = dict(smoke=(31, 128)) if args.smoke else MATRICES
    for name, (n, k) in matrices.items():
        for rows in ([17] if args.smoke else args.rows):
            row = benchmark(lib, workspace, rows, n, k, args.k_chunk, not args.smoke)
            row["matrix"] = name
            output["results"].append(row)
            save(args.output, output)
            print(name, rows, row["event_ms"]["median"], row["tflops"], row["passed"], flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    with torch.inference_mode():
        main()
