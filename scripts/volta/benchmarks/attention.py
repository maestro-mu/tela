#!/usr/bin/env python3
"""Existing PyTorch CUTLASS Sm70 SDPA: oracle, backend evidence, full-head timings."""

import argparse
import math

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from common import environment, errors, measure, prepare_gpu, save, telemetry


def oracle():
    # Fixed before timing: FP16 output, relative L2 <= .002 and max abs <= .003.
    results = []
    for qrows, krows, causal, mask_kind in [(17, 31, False, "none"),
            (129, 131, False, "padding"), (17, 31, True, "none"),
            (17, 31, False, "all_masked")]:
        q = torch.randn(1, 2, qrows, 128, device="cuda", dtype=torch.float16)
        k = torch.randn(1, 2, krows, 128, device="cuda", dtype=torch.float16)
        v = torch.randn_like(k)
        bias = None
        if mask_kind != "none":
            # Aligned backing stride is a CUTLASS requirement, independent of logical K tail.
            bias = torch.zeros(1, 2, qrows, math.ceil(krows / 8) * 8, device="cuda", dtype=q.dtype)[..., :krows]
            bias[..., -3:] = -torch.inf
            if mask_kind == "all_masked":
                bias.fill_(-torch.inf)
        scores = q.double() @ k.double().transpose(-2, -1) / math.sqrt(128)
        if bias is not None:
            scores += bias.double()
        if causal:
            scores.masked_fill_(~torch.ones(qrows, krows, device="cuda", dtype=torch.bool).tril(), -torch.inf)
        expected = torch.softmax(scores, -1).nan_to_num() @ v.double()
        try:
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                actual = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, is_causal=causal)
            error = errors(actual, expected)
            passed = error["finite"] and error["relative_l2"] <= .002 and error["max_abs"] <= .003
            results.append(dict(q=qrows, k=krows, causal=causal, mask=mask_kind,
                                error=error, passed=passed, dtype=str(actual.dtype)))
        except RuntimeError as exc:
            results.append(dict(q=qrows, k=krows, causal=causal, mask=mask_kind,
                                supported=False, reason=str(exc)))
    return results


def benchmark(length, heads, repeats, warmup, dtype=torch.float16):
    q, k, v = [torch.randn(1, heads, length, 128, device="cuda", dtype=dtype) for _ in range(3)]
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        fn = lambda: F.scaled_dot_product_attention(q, k, v)
        actual = fn()
        # Sample query oracle retains all K and V, never a full N*N score matrix.
        indices = torch.tensor([0, length // 2, length - 1], device="cuda")
        reference = torch.softmax(q[:, :, indices].double() @ k.double().transpose(-2, -1) / math.sqrt(128), -1) @ v.double()
        error = errors(actual[:, :, indices], reference)
        del actual
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
        kernels = [e.key for e in prof.key_averages() if "attention" in e.key.lower() or "fmha" in e.key.lower()]
        result = measure(fn, warmup, repeats)
        # Separate layout path: [B,L,H*d] views -> SDPA -> contiguous [B,L,H*d].
        packed = [x.transpose(1, 2).contiguous().flatten(2) for x in (q, k, v)]
        def forward():
            a, b, c = [x.view(1, length, heads, 128).transpose(1, 2) for x in packed]
            return F.scaled_dot_product_attention(a, b, c).transpose(1, 2).contiguous().flatten(2)
        forward_output = forward()
        forward_error = errors(forward_output[:, indices].view(1, 3, heads, 128).transpose(1, 2), reference)
        del forward_output, reference
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as prof:
            forward()
            torch.cuda.synchronize()
        forward_kernels = [e.key for e in prof.key_averages() if "attention" in e.key.lower() or "fmha" in e.key.lower()]
        full = measure(forward, warmup, repeats)
        full.update(error=forward_error, kernels=forward_kernels)
    tflops = 4 * heads * length * length * 128 / (result["event_ms"]["median"] / 1000) / 1e12
    result.update(length=length, heads=heads, dim=128, tflops=tflops,
                  peak_fraction=tflops / (112 if dtype == torch.float16 else 14), error=error,
                  passed=error["finite"] and error["relative_l2"] <= .002 and error["max_abs"] <= .003,
                  kernels=kernels, forward_with_layout=full,
                  qkv_bytes=3 * q.numel() * q.element_size(),
                  dtype=f"{dtype} Q/K/V/output; CUTLASS FP32 accumulators and softmax",
                  reference_peak_tflops=112 if dtype == torch.float16 else 14,
                  telemetry_after=telemetry())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--lengths", nargs="+", type=int, default=[1024, 4096, 8192, 16384, 31222, 34878, 31942, 35598, 75626, 76658])
    parser.add_argument("--dtype", choices=["fp16", "fp32"], default="fp16")
    args = parser.parse_args()
    prepare_gpu()
    torch.manual_seed(702026)
    output = dict(environment=environment(), tolerance=dict(relative_l2=.002, max_abs=.003),
                  oracle=oracle(), results=[])
    save(args.output, output)
    for length in args.lengths:
        output["results"].append(benchmark(length, 56, 30 if length < 20000 else 5, 10 if length < 20000 else 3,
                                           torch.float16 if args.dtype == "fp16" else torch.float32))
        save(args.output, output)
        row = output["results"][-1]
        print(length, row["event_ms"]["median"], row["tflops"], row["passed"], flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    with torch.inference_mode():
        main()
