#!/usr/bin/env python3
"""Same-QKV prior leaves, error decomposition and a prefrozen Sage math tier."""
import argparse
import ctypes as C
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from candidates import bind, I, P
from common import environment, measure, save
from compare_gemm import metrics
from numeric_attention import checked, digest, library, pointer, reference, rows_for_head, stream
from numeric_comparison import native_output, scan
from scaling_attention import captures

SCALE = float(torch.tensor(1 / math.sqrt(128), dtype=torch.float32))
CONTRACT = dict(version="same-bf16-centred-qkv-sage-math-v1", official_gate=False,
    input="Q=BF16(rawQ), K=BF16(BF16(rawK)-mean_fp32(BF16(rawK))), V=BF16(rawV); native and reference receive identical rounded tensors",
    reference="independent FP64 QK, natural softmax and PV of those same tensors",
    sage="Sage eed55afe8c3213a2e32a7d6aec150fd79d6e49f5 math only: Q128/K64 INT8 blocks over full source rows, FP32 Q*scale*log2e before amax, scale=amax/127, sign-half-away then truncation; FP64 reconstructed scores and softmax/PV; V half; output BF16",
    omitted="actual Sage FP32 online softmax, half P and tilewise half PV arithmetic; no official native Sage kernel claim",
    bar="per-head relL2(nativeBF16,R) <= relL2(sageMathBF16,R)+relL2(BF16(FP32(R)),R)",
    origin="upstream 6e629214acb5a4af14f38e0318350225467aea68 native/tests/l0/kernels_attn_dense.cpp:136-151 equation; this independent mathematical tier is fork-owned",
    old_gates="unchanged raw .004, row, absolute and prepared LSE results retained separately; no threshold approval implied")


def quantized(tensor, block, factor):
    rows, dim = tensor.shape
    padded = F.pad(tensor.float() * factor, (0, 0, 0, (-rows) % block)).reshape(-1, block, dim)
    scale = padded.abs().amax((1, 2)) / 127
    denominator = scale.clamp_min(torch.finfo(torch.float32).tiny)
    values = padded / denominator[:, None, None]
    codes = (values + torch.where(values >= 0, .5, -.5)).to(torch.int8)
    return codes.reshape(-1, dim)[:rows], scale.repeat_interleave(block)[:rows]


def relative(actual, expected):
    return float((actual.double()-expected).norm()/expected.norm().clamp_min(1e-300))


def error_pair(out, lse, ref, log_ref):
    error = metrics(out, ref)
    error["lse_max_abs"] = float((lse.double()-log_ref).abs().max())
    return error


def decomposition(q, k, v, rows, actual_lse, prepared):
    operands = [x.double() for x in (q, k, v)]
    half = prepared
    raw, raw_log = reference(*operands, rows)
    variants = {}
    for mask in range(1, 8):
        a, b, c = [half[i] if mask & (1 << i) else operands[i] for i in range(3)]
        out, log = reference(a, b, c, rows)
        variants["".join(name for i, name in enumerate("qkv") if mask & (1 << i))] = error_pair(out, log, raw, raw_log)
    score64 = half[0][rows] @ half[1].T * SCALE
    score32 = half[0][rows].float() @ half[1].float().T
    score32 *= SCALE
    delta = score32.double()-score64
    log64 = score64.logsumexp(-1)
    ulp = (torch.nextafter(log64.float(), torch.full_like(log64.float(), torch.inf))-log64.float()).double().abs()
    native_delta = actual_lse.double()-log64
    row = int(native_delta.abs().argmax())
    probability = score64.softmax(-1)
    converted_p = probability.half().double() @ half[2]
    return dict(half_components=variants,
        normalized_p_half=metrics(converted_p, probability @ half[2]),
        note="normalized-P probe is not the online unnormalized-P kernel; FP32 QK is SIMT/cuBLAS, not assumed bit-exact to Volta HMMA",
        qk_fp32_logit_max_abs=float(delta.abs().max()),
        qk_fp32_common_offset_max_abs=float(delta.mean(-1).abs().max()),
        qk_fp32_centred_max_abs=float((delta-delta.mean(-1, keepdim=True)).abs().max()),
        qk_fp32_exact_lse_max_abs=float((score32.double().logsumexp(-1)-log64).abs().max()),
        score_cast_only_lse_max_abs=float((score64.float().double().logsumexp(-1)-log64).abs().max()),
        fp32_logsumexp_lse_max_abs=float((torch.logsumexp(score32, -1).double()-log64).abs().max()),
        native_lse_max_abs=float(native_delta.abs().max()),
        native_lse_max_relative=float((native_delta.abs()/log64.abs().clamp_min(1e-300)).max()),
        native_lse_max_ulp=float((native_delta.abs()/ulp.clamp_min(1e-300)).max()),
        worst=dict(query=rows[row], native=float(actual_lse[row]), reference=float(log64[row]),
            ulp=float(ulp[row]), error=float(native_delta[row]),
            softmax_max_probability=float(probability[row].max()),
            top2_score_gap=float(torch.topk(score64[row], 2).values.diff().abs()[0]),
            top_key_raw=int((operands[0][rows[row]] @ operands[1].T).argmax()),
            top_key_half=int(score64[row].argmax())))


def prior_leaves(q, k, v, prior):
    rows, heads, dim = q.shape
    scale = (v.abs().amax((0, 2))/32768).clamp_min(torch.finfo(torch.float32).tiny)
    operands = [q.half(), k.half(), (v/scale[None, :, None]).half()]
    out, lse = torch.empty_like(q), torch.empty(heads, rows, device="cuda")
    def tls():
        code = prior.prior_attention(*map(pointer, operands), pointer(out), pointer(lse),
            rows, rows, heads, heads, dim, 1, 0, -1, stream())
        if code:
            raise RuntimeError(prior.prior_error().decode())
        out.mul_(scale[None, :, None])
    allocated = torch.cuda.memory_allocated()
    tls_timing = measure(tls, warmup=1, repeats=3)
    result = dict(tls=dict(timing=tls_timing, finite_output=scan(out), finite_lse=scan(lse),
        scope="fixed tlsneo native WMMA leaf plus FP32 restore; QK direct half, V uses actual tlsneo peak/32768 rule; prepared postNorm input is not normalized again",
        allocator=dict(allocated_before_bytes=allocated, incremental_peak_bytes=tls_timing["peak_allocated_bytes"]-allocated,
                       output_bytes=out.numel()*4, output_preallocated=True),
        output=out, lse=lse, half_exponent_overflow=sum(int((~torch.isfinite(x)).sum()) for x in operands)))
    for name, values in (("sdpa_half", operands), ("sdpa_fp32", (q, k, v))):
        output = None
        def execute():
            nonlocal output
            output = None
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                output = F.scaled_dot_product_attention(*[x.transpose(0, 1)[None] for x in values], scale=SCALE)
            output = output[0].transpose(0, 1).float()
            if name == "sdpa_half":
                output.mul_(scale[None, :, None])
        allocated = torch.cuda.memory_allocated()
        timing = measure(execute, warmup=1, repeats=3)
        result[name] = dict(timing=timing, finite_output=scan(output), lse_available=False, output=output,
            allocator=dict(allocated_before_bytes=allocated, incremental_peak_bytes=timing["peak_allocated_bytes"]-allocated,
                           output_bytes=output.numel()*4, output_preallocated=False),
            scope="EFFICIENT_ATTENTION forced; half includes output FP32 conversion and V restore; FP32 receives original QKV")
    fa = bind(Path("build-volta-phase2c/libfa2.so"), [("fa2_run", [P]*5+[I]*7+[P], I), ("fa2_error", [], C.c_char_p)])
    half_out = torch.empty_like(operands[0])
    fa_lse = torch.empty_like(lse)
    fa_output = None
    def fa2():
        nonlocal fa_output
        fa_output = None
        code = fa.fa2_run(*map(pointer, operands), pointer(half_out), pointer(fa_lse), rows, rows, heads, heads, dim, 1, 0, stream())
        if code:
            raise RuntimeError(fa.fa2_error().decode())
        fa_output = half_out.float().mul_(scale[None, :, None])
    allocated = torch.cuda.memory_allocated()
    timing = measure(fa2, warmup=1, repeats=3)
    result["fa2"] = dict(timing=timing, finite_output=scan(fa_output), finite_lse=scan(fa_lse),
        scope="fixed peisuke b12f7a8 Sm70 native forward, same half operands as WMMA/SDPA, FP32 output cast and V restore; prepare excluded",
        allocator=dict(allocated_before_bytes=allocated, incremental_peak_bytes=timing["peak_allocated_bytes"]-allocated,
                       output_bytes=fa_output.numel()*4, output_preallocated=False,
                       preallocated_half_output_bytes=half_out.numel()*2), output=fa_output, lse=fa_lse)
    return result


def peer_error(peer, rows, head, ref, log_ref):
    out = peer["output"][rows, head]
    result = metrics(out, ref)
    error = out.double()-ref
    relative_rows = error.norm(dim=-1)/ref.norm(dim=-1).clamp_min(1e-300)
    result["max_row_relative_l2"] = float(relative_rows.max())
    result["lse_max_abs"] = float((peer["lse"][head, rows].double()-log_ref).abs().max()) if "lse" in peer else None
    return result


def compare_tier_bits(args):
    libraries = {name: library(path) for name, path in (("old", args.bit_reference), ("new", args.library))}
    report = dict(environment=environment(), contract=CONTRACT,
        scope="whole-output/LSE equivalence on identical explicit BF16/centred-K tier inputs; no oracle recomputation",
        binary_sha256={name: digest(path) for name, path in (("old", args.bit_reference), ("new", args.library))}, results=[])
    for source, tensors in captures(args.captures):
        rounded = [x.bfloat16().float() for x in tensors]
        rounded[1] = (rounded[1]-rounded[1].mean(0, keepdim=True)).bfloat16().float()
        with native_output(libraries["old"], *rounded) as old, native_output(libraries["new"], *rounded) as new:
            exact = all(torch.equal(old[name].view(torch.int32), new[name].view(torch.int32)) for name in ("out", "lse"))
            if not exact or any(row["admission"] or not row["finite_output"] or not row["finite_lse"] for row in (old, new)):
                raise RuntimeError("centred-BF16 tier changed output/LSE or admission")
            report["results"].append(dict(step=source["step"], block=source["block"], source=source, bit_exact=True))
        save(args.output, report)
        print(source["step"], source["block"], "tier bit-exact", flush=True)
        del tensors, rounded, old, new
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=Path("build-volta-scaling/libcomponent-heads.so"))
    parser.add_argument("--captures", type=Path, default=Path("build-volta-numeric/activation"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--peers-only", action="store_true")
    parser.add_argument("--bits-only", action="store_true")
    parser.add_argument("--bit-reference", type=Path, default=Path("build-volta-scaling/libcomponent-heads-v1.so"))
    args = parser.parse_args()
    if args.bits_only:
        compare_tier_bits(args)
        return
    contract = args.output.with_suffix(".contract.json")
    if contract.exists():
        if json.loads(contract.read_text()) != CONTRACT:
            raise ValueError("refusing to change prefrozen precision contract")
    else:
        save(contract, CONTRACT)
    lib = library(args.library)
    prior_path = Path("build-volta-prior/libprior.so")
    prior = bind(prior_path, [("prior_attention", [P]*5+[I]*8+[P], I), ("prior_error", [], C.c_char_p)])
    report = dict(environment=environment(), contract_sha256=digest(contract), contract=CONTRACT,
        binary_sha256=digest(args.library), tlsneo_sha="b61a7fbb425650accaa0a1021a055ed4b0e5dd17",
        fa2_binary_sha256=digest(Path("build-volta-phase2c/libfa2.so")),
        tlsneo_binary_sha256=digest(prior_path), results=[])
    for source, tensors in captures(args.captures):
        q, k, v = tensors
        peers = prior_leaves(q, k, v, prior)
        entry = dict(step=source["step"], block=source["block"], source=source,
            peers={name: {key: value for key, value in peer.items() if key not in ("output", "lse")} for name, peer in peers.items()}, heads=[])
        if args.peers_only:
            for head in range(q.shape[1]):
                rows, _ = rows_for_head(q, k, v, head, source["segments"], False)
                ref, log_ref = reference(q[:, head], k[:, head], v[:, head], rows)
                entry["heads"].append(dict(head=head, rows=rows,
                    peers={name: peer_error(peer, rows, head, ref, log_ref) for name, peer in peers.items()}))
            report["results"].append(entry)
            save(args.output, report)
            print(source["step"], source["block"], "peers", flush=True)
            del tensors, q, k, v, peers
            torch.cuda.empty_cache()
            continue
        rounded = [x.bfloat16().float() for x in tensors]
        rounded[1] = (rounded[1]-rounded[1].mean(0, keepdim=True)).bfloat16().float()
        with native_output(lib, *tensors) as native, native_output(lib, *rounded) as tier:
            entry["native_admission"] = native["admission"]
            entry["tier_admission"] = tier["admission"]
            for head in range(q.shape[1]):
                rows, _ = rows_for_head(q, k, v, head, source["segments"], False)
                raw, raw_log = reference(q[:, head], k[:, head], v[:, head], rows)
                row = dict(head=head, rows=rows, peers={})
                for name, peer in peers.items():
                    row["peers"][name] = peer_error(peer, rows, head, raw, raw_log)
                if source["block"] == 49:
                    halves = [torch.empty(q.shape[0], 128, device="cuda", dtype=torch.float16) for _ in range(3)]
                    qe, ke = [torch.empty(q.shape[0], device="cuda", dtype=torch.int32) for _ in range(2)]
                    ve, flags = torch.empty(1, device="cuda", dtype=torch.int32), torch.empty(2, device="cuda", dtype=torch.int32)
                    checked(lib, lib.component_prepared_head(q.shape[0], q.shape[0], q.shape[1], 0, head,
                        pointer(native["scratch"]), native["workspace_bytes"], *map(pointer, (*halves, qe, ke, ve, flags)), stream()))
                    prepared = [torch.ldexp(x.double(), exponent[:, None]) for x, exponent in zip(halves, (qe, ke, ve))]
                    row["decomposition"] = decomposition(q[:, head], k[:, head], v[:, head], rows, native["lse"][head, rows], prepared)
                    del halves, qe, ke, ve, flags, prepared
                bq, bk, bv = [x[:, head] for x in rounded]
                ref, _ = reference(bq, bk, bv, rows)
                cq, sq = quantized(bq, 128, SCALE * 1.44269504)
                ck, sk = quantized(bk, 64, 1.)
                score = (cq[rows].double() @ ck.double().T) * sq[rows, None].double() * sk[None].double() * math.log(2)
                sage = (score.softmax(-1) @ bv.half().double()).float().bfloat16().float()
                n_error = relative(tier["out"][rows, head].bfloat16().float(), ref)
                s_error, floor = relative(sage, ref), relative(ref.float().bfloat16().float(), ref)
                row["sage_math_tier"] = dict(native_relative_l2=n_error, sage_math_relative_l2=s_error,
                    bf16_output_floor=floor, bar=s_error+floor, passed=n_error <= s_error+floor)
                entry["heads"].append(row)
        entry["sage_math_tier_passed_heads"] = sum(h["sage_math_tier"]["passed"] for h in entry["heads"])
        report["results"].append(entry)
        save(args.output, report)
        print(source["step"], source["block"], entry["sage_math_tier_passed_heads"], flush=True)
        del tensors, q, k, v, peers, rounded, native, tier, peer
        del bq, bk, bv, cq, sq, ck, sk, score, sage, ref, raw, raw_log
        torch.cuda.empty_cache()
    save(args.output, report)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
