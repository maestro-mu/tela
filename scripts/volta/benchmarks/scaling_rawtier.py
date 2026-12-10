#!/usr/bin/env python3
"""Prefrozen raw-FP32 algorithm comparison, separate from legal Sage dtype tier."""
import argparse
import json
import math
from pathlib import Path

import torch

from common import environment, save
from numeric_attention import digest, library, reference, rows_for_head
from numeric_comparison import native_output
from scaling_attention import captures
from scaling_precision import quantized, relative, SCALE

CONTRACT = dict(version="raw-fp32-sage-algorithm-v1", official_gate=False,
    input="original raw FP32 postNorm/RoPE QKV; no centering or source dtype rounding",
    native="actual normal production head-dispatch output, rounded BF16 only for this comparison",
    reference="FP64 attention of identical original QKV",
    baseline="Sage Q128/K64 per-block INT8 algorithm with Q temperature/log2e before FP32 amax and sign-half-away rounding; exact FP64 reconstructed scores and softmax/PV, V half, output BF16",
    bar="per-head relL2(nativeBF16,R) <= relL2(sageAlgorithmBF16,R)+relL2(BF16(FP32(R)),R)",
    limitations="Sage API does not accept FP32. This is explicitly a fork-owned mathematical extrapolation, not real Sage kernel or official fixture qualification; omits P half, tilewise half PV and online FP32 arithmetic",
    approval="old raw/row/LSE failures retained; this experimental comparison does not approve changing or deferring any acceptance bar")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    contract = args.output.with_suffix(".contract.json")
    if contract.exists() and json.loads(contract.read_text()) != CONTRACT:
        raise ValueError("refusing to replace the frozen raw-FP32 contract")
    save(contract, CONTRACT)
    binary = Path("build-volta-scaling/libcomponent-heads.so")
    lib = library(binary)
    report = dict(environment=environment(), contract=CONTRACT, contract_sha256=digest(contract),
                  binary_sha256=digest(binary), results=[])
    for source, tensors in captures(Path("build-volta-numeric/activation")):
        q, k, v = tensors
        entry = dict(step=source["step"], block=source["block"], source=source, heads=[])
        with native_output(lib, *tensors) as state:
            if state["admission"] or not state["finite_output"]["finite"]:
                raise RuntimeError("failed native raw comparison output")
            for head in range(56):
                rows, _ = rows_for_head(q, k, v, head, source["segments"], False)
                ref, _ = reference(q[:, head], k[:, head], v[:, head], rows)
                cq, sq = quantized(q[:, head], 128, SCALE*1.44269504)
                ck, sk = quantized(k[:, head], 64, 1.)
                score = (cq[rows].double() @ ck.double().T) * sq[rows, None].double() * sk[None].double() * math.log(2)
                baseline = (score.softmax(-1) @ v[:, head].half().double()).float().bfloat16().float()
                n_error = relative(state["out"][rows, head].bfloat16().float(), ref)
                s_error = relative(baseline, ref)
                floor = relative(ref.float().bfloat16().float(), ref)
                entry["heads"].append(dict(head=head, rows=rows, native_relative_l2=n_error,
                    sage_algorithm_relative_l2=s_error, bf16_output_floor=floor, bar=s_error+floor,
                    passed=n_error <= s_error+floor))
        entry["passed_heads"] = sum(h["passed"] for h in entry["heads"])
        report["results"].append(entry)
        save(args.output, report)
        print(source["step"], source["block"], entry["passed_heads"], flush=True)
        del tensors, q, k, v, state, ref, cq, sq, ck, sk, score, baseline
        torch.cuda.empty_cache()


if __name__ == "__main__":
    with torch.inference_mode():
        main()
