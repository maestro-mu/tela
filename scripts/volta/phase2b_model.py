#!/usr/bin/env python3
"""Calibrate the preserved Phase 2A model using checked Phase 2B leaf timings."""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import performance_model as pm


def quantity(value, kind="measured"):
    return dict(value=value, kind=kind, source="phase2b_leaf" if kind == "measured" else "phase2b_projection")


def checked_cases(manifest, model):
    if manifest["environment"]["cc"] != 70 or manifest["status"] != "passed":
        raise ValueError("requires successful sm70 production leaf results")
    cases = {}
    for row in manifest["cases"]:
        if row["test"] not in {"bf16", "int8"} or row["m"] not in {30801, 34457}:
            continue
        if row["nan"] or row["inf"] or row["rel_l2"] != 0 or row["median_s"] <= 0:
            raise ValueError("numeric gate failed")
        phase = row["phase_single_warm_call"]
        if set(phase) != {"weight_cast_s", "input_cast_s", "dot_and_sum_s", "epilogue_s"} or any(
                not math.isfinite(value) or value <= 0 for value in [row["median_s"], *phase.values()]):
            raise ValueError("invalid stage timing")
        if row["test"] == "int8" and (row["code_dot_max_abs"] != 0 or row["k_chunk"] != 1024):
            raise ValueError("provisional INT8 contract changed")
        key = (row["test"], row["m"], row["n"], row["k"])
        if key in cases:
            raise ValueError("duplicate measured shape")
        cases[key] = row
    expected = {(kind, m, n, k) for kind in ["bf16", "int8"] for m in [30801, 34457] for n, k in pm.matrices(model)}
    if set(cases) != expected:
        raise ValueError("requires four production N/K pairs at both measured M for BF16 and INT8")
    return cases


def update(source, manifest):
    model = pm.validate(source)["model"]
    cases = checked_cases(manifest, model)
    raw = copy.deepcopy(source)
    raw["source_sha"] = "5422ee62f47704f5a5909b3d0160e9fd9527d640"
    raw["sources"]["phase2b_leaf"] = (
        "docs/volta/benchmarks/phase-2b-leaf.json; full M30801/34457 N/K matched, warmup3/repeat5, "
        "event median total; stage proportions from one instrumented warm call. All outputs finite, 3x3 sampled full-K oracle.")
    raw["sources"]["phase2b_projection"] = (
        "3% projection work remains an assumption; measured BF16 FP32 total at matching M/N/K times .03. "
        "Not a measured model BF16 share. INT8 optimization never discounts FP32 projection. "
        "INT64 replaces the old FP32 sum reserve: add (8-4)*chunk_rows*2*ffn bytes; fusion/lifetimes still unintegrated.")
    for workload in raw["workloads"].values():
        points = workload.get("measurements", {})
        new_gemm, new_cast, new_projection = [], [], []
        for old in points.get("gemm", []):
            key = tuple(old[name]["value"] for name in ["m", "n", "k"])
            if ("int8", *key) not in cases:
                new_gemm.append(old)
                continue
            integer, bf16 = cases["int8", *key], cases["bf16", *key]
            phase = integer["phase_single_warm_call"]
            ratio = integer["median_s"] / sum(phase.values())
            base = {name: quantity(value) for name, value in zip(["m", "n", "k"], key)}
            new_gemm.append(dict(base, seconds=quantity(phase["dot_and_sum_s"] * ratio)))
            new_cast.append(dict(base, seconds=quantity((sum(phase.values()) - phase["dot_and_sum_s"]) * ratio)))
            new_projection.append(dict(base, seconds=quantity(model["projection_fraction"] * bf16["median_s"], "estimate")))
        if new_projection:
            points["gemm"] = new_gemm
            points["conversion"] = new_cast
            points["projection"] = new_projection
    for scenario in raw["scenarios"].values():
        extra = 4 * scenario["chunk_rows"]["value"] * 2 * model["ffn"] / pm.GIB
        scenario["other_vram_gib"] = dict(value=scenario["other_vram_gib"]["value"] + extra,
                                          kind="estimate", source="phase2b_projection")
    pm.calculate(raw)
    return raw


def status(source, raw):
    old = {(r["workload"], r["backend"], r["scenario"]): r for r in pm.calculate(source)["results"]}
    data = pm.validate(raw)
    rows = []
    for result in pm.calculate(raw)["results"]:
        if result["scenario"] != "standard" or result["workload"] not in {"practical-141", "practical-158"}:
            continue
        before = old[result["workload"], result["backend"], result["scenario"]]
        non_attention = result["total_s"] - result["stages"]["attention_s"]
        baseline = data["workloads"][result["workload"]]["comfy_total_s"]
        rows.append(dict(workload=result["workload"], backend=result["backend"], phase2a_reference_s=before["total_s"],
                         total_s=result["total_s"], delta_s=result["total_s"]-before["total_s"], baseline_s=baseline,
                         conditional_cost_ratio=baseline/result["total_s"], stages=result["stages"],
                         peak_gib=result["memory"]["peak_gib"], unknown_integration_extra_s=None,
                         targets=[dict(target_s=t, required_attention_peak_fraction=(
                             result["attention_pflops"]*1e15/((t-non_attention)*112e12) if t > non_attention else None))
                                  for t in [500, 600]], quality="unverified; no measured model speedup"))
    return dict(kind="estimate calibrated by sm70 leaf measurements; optimized backend remains hypothetical",
                bf16_fp32_fraction=1, bf16_fraction_scope="new BF16 leaf only; model projection share still assumed 3%",
                results=rows, unmatched_shapes="daily/high retain Phase 2A calibration; no extrapolation from representative M",
                limitations="phase split uses one warm trace normalized to median; graph/fusion/norm/RoPE/LoRA are unmeasured",
                raw_int8_policy="71-78 TFLOP/s experiment only; Phase2A split43-44 retained as historical FP32-sum baseline")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("scripts/volta/phase-2a-input.json"))
    parser.add_argument("--leaf", type=Path, default=Path("docs/volta/benchmarks/phase-2b-leaf.json"))
    parser.add_argument("--output", type=Path, default=Path("scripts/volta/phase-2b-input.json"))
    parser.add_argument("--status", type=Path, default=Path("docs/volta/benchmarks/phase-2b-model.json"))
    args = parser.parse_args()
    original = json.loads(args.input.read_text())
    raw = update(original, json.loads(args.leaf.read_text()))
    args.output.write_text(json.dumps(raw, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    report = status(original, raw)
    report["phase2a_input_sha256"] = hashlib.sha256(args.input.read_bytes()).hexdigest()
    report["leaf_sha256"] = hashlib.sha256(args.leaf.read_bytes()).hexdigest()
    args.status.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
