#!/usr/bin/env python3
"""Policy-specific measured component budgets over the approved capacity solver."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import phase2b_rework_model as rework
from phase2c1_model import FIELDS, median_vector, number
from report_io import write_rows
from collect_numeric_comparison import output_passed


POLICIES = ("normal", "strict", "diagnostic")
ARRAYS = ("results", "recommended_by_margin", "recommended_excluding_load", "infeasible", "semantic_sensitivity")


def measurement(row, length):
    if (type(length) is not int or length <= 0 or row.get("length") != length or row.get("passed") is not True or
        row.get("finite_all") is not True or type(row.get("admission")) is not int or row["admission"] != 0 or
        any(row.get(key) != expected for key, expected in
            [("heads", 56), ("kv_heads", 56), ("dim", 128), ("family", "h3"), ("rope_pairs", 48)]) or
        row.get("causal") is not False or row.get("full_k") is not True):
        raise ValueError("requires admitted full H3 component measurement")
    if len(row["head_errors"]) != 56 or number(row["lse_abs"]) >= .005:
        raise ValueError("incomplete head/LSE oracle")
    for head in row["head_errors"]:
        if number(head["relative_l2"]) >= .004 or number(head["max_abs"]) >= .004:
            raise ValueError("synthetic component head oracle failed")
    expected = sorted({0, length // 4, length // 2, 3 * length // 4, length - 1})
    if length <= 1024:
        expected = list(range(length))
    if row["sampled_rows"] != expected:
        raise ValueError("incomplete stratified query oracle")
    for key in ("workspace_bytes", "raw_qkv_bytes", "external_output_bytes", "minimum_live_bytes"):
        if type(row[key]) is not int or row[key] <= 0:
            raise ValueError("invalid component live-set bytes")
    elements = length * 56 * 128
    if (row["raw_qkv_bytes"] != 12 * elements or row["external_output_bytes"] != 4 * elements + 4 * length * 56 or
        row["minimum_live_bytes"] != row["workspace_bytes"] + row["raw_qkv_bytes"] + row["external_output_bytes"] or
        row["workspace_bytes"] < 18 * elements):
        raise ValueError("inconsistent raw/staged/half/output lifetime")
    if len(row["timing"]) < 2:
        raise ValueError("requires repeated timing rounds")
    for run in row["timing"]:
        if run["warmup"] < 1 or run["count"] < 3 or run["count"] != len(run["samples"]):
            raise ValueError("incomplete timing round")
        for sample in run["samples"]:
            for key in FIELDS:
                number(sample[key], True)
            if not math.isclose(sample["total_ms"], sum(sample[key] for key in FIELDS[:4]), rel_tol=2e-5, abs_tol=.001):
                raise ValueError("overlapping or incomplete invocation timing")


def normalized(report):
    if report.get("passed") is not True:
        raise ValueError("policy performance gate did not pass")
    reports = {policy: {"results": []} for policy in POLICIES}
    lengths = set()
    for case in report["results"]:
        length = case["length"]
        if length in lengths or set(case["policies"]) != set(POLICIES):
            raise ValueError("duplicate length or incomplete policy comparison")
        lengths.add(length)
        for policy in POLICIES:
            row = case["policies"][policy]
            measurement(row, length)
            reports[policy]["results"].append(dict(length=length, passed=True,
                rounds=[dict(before=row, after=row)]))
        rows = case["policies"]
        saved = 2 * ((16 * length * 56 + 255) // 256 * 256) + 256
        if (rows["strict"]["workspace_bytes"] - rows["normal"]["workspace_bytes"] != saved or
            rows["strict"]["workspace_bytes"] != rows["diagnostic"]["workspace_bytes"]):
            raise ValueError("policy scratch does not match removed Q/K error and V-peak lifetime")
    if not lengths:
        raise ValueError("missing policy measurements")
    return reports


def gemm_for_policy(report, policy):
    present = ["policies" in row for row in report["results"]]
    if not any(present):
        return report
    if not all(present) or report.get("passed") is not True:
        raise ValueError("incomplete numeric-policy GEMM report")
    output = []
    for row in report["results"]:
        if row.get("qualified") is not True or set(row["policies"]) != set(POLICIES):
            raise ValueError("incomplete GEMM policy comparison")
        mode = row["policies"][policy]
        if (mode.get("passed") is not True or mode.get("finite_all") is not True or
            type(mode.get("status")) is not int or mode["status"] != 0 or
            type(mode.get("warnings")) is not int or mode["warnings"] != 0 or
            mode.get("sampled_bit_exact_to_normal") is not True or mode.get("original_per_cell_bound_pass") is not True):
            raise ValueError("unqualified GEMM numeric policy")
        point = {key: copy.deepcopy(value) for key, value in row.items() if key != "policies"}
        point.update(qualified=True, timings=copy.deepcopy(mode["timings"]), status=mode["status"],
            finite_all=mode["finite_all"], error=copy.deepcopy(mode["error"]))
        output.append(point)
    return dict(results=output, numeric_policy=policy)


def sensitivity(config, results, attention, real_attention, numeric_comparison):
    frequencies = config["semantic_frequencies"]
    if (not frequencies or len(set(frequencies)) != len(frequencies) or
        any(isinstance(f, bool) or not isinstance(f, (int, float)) or not math.isfinite(f) or not 0 <= f <= 1 for f in frequencies)):
        raise ValueError("invalid semantic frequency sensitivity")
    if real_attention is None:
        return []
    matched = {row["length"]: row for row in attention["results"]}
    compared = {(r["step"], r["block"]): r for r in (numeric_comparison or {}).get("results", [])}
    costs = {}
    measurements = list(real_attention.get("performance", []))
    for capture in real_attention.get("full", []):
        length, heads, dim = capture["source"]["tensors"]["q"]["shape"]
        normal = capture["policies"]["normal"]
        if normal.get("native_leaf") != "semantic Q64/K64":
            continue
        if dim != 128 or heads != 56 or len(normal["heads"]) != heads:
            raise ValueError("requires matched full real H3 shape and oracle")
        comparison = compared.get((capture["step"], capture["block"]))
        gates = dict(raw_strict_passed=all(h["raw"]["passed"] for h in normal["heads"]),
            prepared_output_passed=all(output_passed(h["prepared"], h["v_peak"], True) for h in normal["heads"]),
            prepared_lse_passed=all(h["prepared"]["lse_passed"] for h in normal["heads"]),
            bf16_comparison_v1_output_passed=None if comparison is None else comparison["bf16_comparison_output_passed"],
            component_acceptance_v1_passed=None if comparison is None else comparison["comparison_passed"])
        for policy, sample in capture["policies"].items():
            if policy == "strict" and sample["admission"] != 0:
                continue
            measurements.append(dict(length=length, heads=heads, policy=policy, admission=sample["admission"],
                leaf="semantic", finite_all=sample["finite_all"], passed=sample["passed"],
                attention_ms=sample["stages_ms"]["attention_ms"], numeric_gates=gates,
                capture=dict(step=capture["step"], block=capture["block"])))
    for sample in measurements:
        length, policy = sample["length"], sample["policy"]
        if policy not in POLICIES or length not in matched or sample.get("finite_all") is not True:
            raise ValueError("requires full-finite matched real activation performance")
        if (sample.get("heads") != 56 or type(sample.get("admission")) is not int or sample["admission"] != 0 or
            sample.get("leaf") != "semantic"):
            raise ValueError("requires full-head admitted semantic measurement")
        number(sample["attention_ms"], True)
        costs.setdefault((length, policy), []).append(sample)
    rows = []
    for result in results:
        length = result["attention_length"]
        policy = result["numeric_policy"]
        measured = costs.get((length, policy))
        if not measured:
            continue
        synthetic = matched[length]["policies"][policy]
        vector = median_vector([sample for run in synthetic["timing"] for sample in run["samples"]])
        values = sorted(m["attention_ms"] for m in measured)
        real_ms = values[len(values) // 2] if len(values) % 2 else sum(values[len(values) // 2 - 1:len(values) // 2 + 1]) / 2
        names = {name for m in measured for name in m.get("numeric_gates", {})}
        qualification = {name: dict(passed=sum(m.get("numeric_gates", {}).get(name) is True for m in measured),
            failed=sum(m.get("numeric_gates", {}).get(name) is False for m in measured),
            unknown=sum(m.get("numeric_gates", {}).get(name) is None for m in measured)) for name in sorted(names)}
        for fraction in frequencies:
            extra = result["stages"]["attention_s"] * fraction * (real_ms / vector["attention_ms"] - 1)
            rows.append(dict(workload=result["workload"], scenario=result["scenario"], numeric_policy=policy,
                margin_gib=result["margin_gib"], semantic_fraction_assumed=fraction, synthetic_attention_ms=vector["attention_ms"],
                real_semantic_median_ms=real_ms, real_measurements=len(measured), extra_attention_s=extra,
                real_semantic_min_ms=values[0], real_semantic_max_ms=values[-1], numeric_qualification=qualification,
                contributing_captures=[m.get("capture") for m in measured], successful_generation_claim=False,
                total_s_fixed_residency=result["total_s"] + extra, peak_gib=result["peak_gib"],
                scope="COST ONLY: every finite admitted real capture contributes, including failed numeric gates; same-length leaf costs, unknown frequency/cross-length behavior; no refit or successful-generation claim"))
    return rows


def calculate(config, gemm, attention, previous, base, comparison, previous_budget, real_attention=None, numeric_comparison=None):
    if type(config.get("schema_version")) is not int or config["schema_version"] != 1 or config.get("policies") != list(POLICIES):
        raise ValueError("invalid policy budget schema")
    if any(type(config.get(key)) is not int or config[key] != 1 for key in ("gemm_future_gain", "attention_future_gain")):
        raise ValueError("achieved gains cannot be counted again")
    reports = normalized(attention)
    old = {(r["workload"], r["scenario"], r["margin_gib"]): r for r in previous_budget["recommended_by_margin"]}
    lengths = {(r["workload"], r["scenario"]): r["shapes"][0]["q"] for r in rework.pm.calculate(base)["results"]
               if r["backend"] == "initial"}
    if not set(lengths.values()) <= {r["length"] for r in attention["results"]}:
        raise ValueError("missing exact workload Attention measurement")
    output = {name: [] for name in ARRAYS}
    for policy in POLICIES:
        budget = rework.calculate(config, gemm_for_policy(gemm, policy), reports[policy], previous, base, comparison)
        rows = [r for r in budget["results"] if r["reuse_staged_q"]]
        for row in rows:
            peers = [p for p in rows if (p["workload"], p["scenario"], p["margin_gib"]) ==
                     (row["workload"], row["scenario"], row["margin_gib"])]
            row["pareto"] = not any(rework.dominates(p, row) for p in peers)
            baseline = old.get((row["workload"], row["scenario"], row["margin_gib"]))
            row.update(numeric_policy=policy, quality="synthetic component oracle passed; generation quality and real trajectory remain unverified",
                gemm_measurement_policy=policy if "policies" in gemm["results"][0] else "historical guarded API",
                attention_length=lengths[row["workload"], row["scenario"]],
                delta_s_over_rework_best=None if baseline is None else row["total_s"] - baseline["total_s"],
                delta_peak_gib_over_rework_best=None if baseline is None else row["peak_gib"] - baseline["peak_gib"],
                real_scaled_frequency=None, attention_fallback_fraction=None, fallback_reserve_gib=0,
                fallback_reserve_kind="no high-precision Attention fallback implemented or credited")
        groups = {(r["workload"], r["scenario"], r["margin_gib"]) for r in rows}
        for group in sorted(groups):
            peers = [r for r in rows if (r["workload"], r["scenario"], r["margin_gib"]) == group]
            output["recommended_by_margin"].append(copy.deepcopy(min(peers, key=lambda r: (r["total_s"], r["peak_gib"]))))
            output["recommended_excluding_load"].append(copy.deepcopy(min(peers, key=lambda r: (r["total_excluding_load_s"], r["peak_gib"]))))
        output["results"].extend(rows)
        output["infeasible"].extend(dict(row, numeric_policy=policy) for row in budget["infeasible"])
    output["semantic_sensitivity"] = sensitivity(config, output["recommended_by_margin"], attention, real_attention, numeric_comparison)
    return dict(kind="policy-specific conditional isolated component budget; no successful generation or full allocator proof",
        old_results_preserved=True, real_scale_frequency="unknown; sensitivity is separate from default budgets",
        real_numeric_gates=None if numeric_comparison is None else numeric_comparison["gate_counts"],
        phase2d_recommended=False if numeric_comparison is not None and numeric_comparison["status"] != "passed" else None,
        configuration=config, **output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("scripts/volta/phase-2c.2-input.json"))
    parser.add_argument("--output", type=Path, default=Path("docs/volta/benchmarks/phase-2c.2-model.json"))
    args = parser.parse_args()
    config = json.loads(args.input.read_text())
    names = ("gemm", "attention", "previous", "base", "comparison", "previous_budget")
    paths = {name: Path(config[name]) for name in names}
    for name in ("real_attention", "numeric_comparison"):
        if config.get(name):
            paths[name] = Path(config[name])
    data = {name: json.loads(path.read_text()) for name, path in paths.items()}
    result = calculate(config, **data)
    result["input_sha256"] = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    result["configuration_sha256"] = hashlib.sha256(args.input.read_bytes()).hexdigest()
    sources = ("phase2c2_model.py", "phase2b_rework_model.py", "phase2c1_model.py", "phase2b5_model.py",
        "performance_model.py", "collect_numeric_comparison.py", "collect_numeric.py", "report_io.py")
    result["source_sha256"] = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in sources}
    write_rows(args.output, result, ARRAYS)


if __name__ == "__main__":
    main()
