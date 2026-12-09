#!/usr/bin/env python3
"""Source-derived Qwen/VAE contracts; GQA expansion is explicit and included in timing."""

import argparse
import math

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from common import environment, errors, measure, prepare_gpu, save


def benchmark(name, qrows, krows, heads, kv_heads, dim, causal):
    q = torch.randn(1, heads, qrows, dim, device="cuda", dtype=torch.float16)
    k, v = [torch.randn(1, kv_heads, krows, dim, device="cuda", dtype=torch.float16) for _ in range(2)]
    direct_supported = True
    reason = None
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        if heads != kv_heads:
            try:
                F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=True)
            except RuntimeError as exc:
                direct_supported, reason = False, str(exc)
        def run():
            kk, vv = k, v
            if heads != kv_heads:
                kk, vv = [t.repeat_interleave(heads // kv_heads, dim=1) for t in (k, v)]
            return F.scaled_dot_product_attention(q, kk, vv, is_causal=causal)
        actual = run()
        indices = sorted({0, qrows // 2, qrows - 1})
        kk, vv = [t.repeat_interleave(heads // kv_heads, dim=1).double() for t in (k, v)]
        scores = q[:, :, indices].double() @ kk.transpose(-2, -1) / math.sqrt(dim)
        if causal:
            scores.masked_fill_(torch.arange(krows, device="cuda")[None, :] > torch.tensor(indices, device="cuda")[:, None], -torch.inf)
        reference = scores.softmax(-1) @ vv
        error = errors(actual[:, :, indices], reference)
        del actual, reference, scores, kk, vv
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
            run()
            torch.cuda.synchronize()
        result = measure(run)
    result.update(name=name, q=qrows, k=krows, heads=heads, kv_heads=kv_heads, dim=dim, causal=causal,
                  direct_gqa_supported=direct_supported, direct_gqa_reason=reason,
                  gqa_strategy="explicit repeat_interleave K/V included in measured time" if heads != kv_heads else "MHA",
                  kernels=[e.key for e in prof.key_averages() if "attention" in e.key.lower() or "fmha" in e.key.lower()],
                  error=error, passed=error["finite"] and error["relative_l2"] <= .002 and error["max_abs"] <= .003)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    prepare_gpu()
    torch.manual_seed(702026)
    output = dict(environment=environment(),
                  shape_source="Qwen config native/src/models/qwen3vl/qwen3vl.h; prompt91 observed; vision1024-square has4096 patches and is an analytic fixture; Comfy video VAE block5/window16/register5 at latent72x40",
                  results=[])
    for spec in [("qwen_prefill_observed", 91, 91, 64, 8, 128, True),
                 ("qwen_prefill_512", 512, 512, 64, 8, 128, True),
                 ("qwen_vision_1024_square", 4096, 4096, 16, 16, 72, False),
                 ("video_vae_window_upper", 1280, 1285, 32, 32, 64, False),
                 ("video_vae_shifted_window", 1280, 1290, 32, 32, 64, False),
                 ("video_vae_global", 5, 14405, 32, 32, 64, False)]:
        output["results"].append(benchmark(*spec))
        save(args.output, output)
        print(spec[0], output["results"][-1]["event_ms"]["median"], flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
