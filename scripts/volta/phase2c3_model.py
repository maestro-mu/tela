#!/usr/bin/env python3
"""Measured scale-selection costs over the existing capacity/residency solver."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import statistics

import phase2c2_model as policy
from report_io import write_rows

ARRAYS = ("recommended_by_margin", "real_sensitivity", "trajectory_sensitivity")
STAGES = ("attention_ms", "range_prepare_ms", "finish_ms")


def number(value):
    return policy.number(value, True)


def native_points(report):
    if report.get("completed_nine") is not True or len(report["results"]) != 9:
        raise ValueError("requires complete paired nine-capture native measurements")
    points = []
    for capture in report["results"]:
        row = capture["variants"]["heads"]
        if row.get("admission") != 0 or row.get("finite_all") is not True:
            raise ValueError("cost needs finite admitted full output even when precision fails")
        oracle = row["oracle"]
        if len(oracle["heads"]) != 56 or sorted(oracle["fast_heads"]+oracle["semantic_heads"]) != list(range(56)):
            raise ValueError("requires a complete disjoint head partition")
        stages = {name: number(row["stages_ms"][name]["median"]) for name in STAGES}
        points.append(dict(step=capture["step"], block=capture["block"],
            semantic_heads=len(oracle["semantic_heads"]), **stages,
            raw_passed=all(h["raw"]["passed"] for h in oracle["heads"]),
            prepared_lse_passed=all(h["prepared"]["lse_passed"] for h in oracle["heads"])))
    if {(p["step"], p["block"]) for p in points} != {(s, b) for s in (0, 3, 7) for b in (0, 24, 49)}:
        raise ValueError("wrong or duplicate capture set")
    return points


def average(points):
    if not points:
        raise ValueError("empty measurement group")
    return {stage: statistics.mean(p[stage] for p in points) for stage in STAGES}


def refit(row, stages, invocations, transform_ms):
    if row["attention_length"] != 30801:
        raise ValueError("real costs cannot be extrapolated to another length")
    result = copy.deepcopy(row)
    replaced = dict(attention_s=invocations*stages["attention_ms"]/1000,
        attention_prepare_s=invocations*(number(transform_ms)+stages["range_prepare_ms"])/1000,
        attention_output_conversion_s=invocations*stages["finish_ms"]/1000)
    delta = sum(value-row["stages"][name] for name, value in replaced.items())
    result["stages"].update(replaced)
    result["total_s"] += delta
    result["total_excluding_load_s"] += delta
    for name in ("extra_s_over_previous", "delta_s_over_rework_best"):
        if result.get(name) is not None:
            result[name] += delta
    result["conditional_comfy_ratio"] *= row["total_s"]/result["total_s"]
    result.update(target_600_gap_s=result["total_s"]-600, target_500_gap_s=result["total_s"]-500,
        successful_generation_claim=False, integrated_allocator_measured=False,
        normalization="synthetic QK Norm/RoPE transform retained inside attention_prepare_s; external block normalization_s also retained; postNorm capture copy timing not substituted",
        quality="cost only; old raw/LSE failures and official fixture/Phase3 quality gates remain open")
    return result


def trajectory_counts(report):
    records = report["results"]
    if len(records) != 400 or {(r["step"], r["block"]) for r in records} != {(s, b) for s in range(8) for b in range(50)}:
        raise ValueError("trajectory must contain every unique 8x50 invocation")
    counts = []
    for row in records:
        tensors = row["tensors"]
        if any(t.get("finite") is not True or t["shape"] != [1, 56, 30801, 128] for t in tensors.values()):
            raise ValueError("unexpected/nonfinite real trajectory shape")
        if any(len(t["scaled_rows"]) != 56 for t in tensors.values()):
            raise ValueError("incomplete trajectory head statistics")
        counts.append(sum(q != 0 or k != 0 for q, k in zip(tensors["q"]["scaled_rows"], tensors["k"]["scaled_rows"])))
    return counts


def calculate(config, synthetic, native, trajectory, scalar_semantic, base_data):
    if config["schema_version"] != 1 or config["invocations"] != 400:
        raise ValueError("unsupported scaling budget schema")
    cfg = copy.deepcopy(base_data["config"])
    data = dict(base_data["data"])
    data["attention"] = synthetic
    budget = policy.calculate(cfg, **data)
    transform = {row["length"]: policy.median_vector([sample for run in row["policies"]["normal"]["timing"]
        for sample in run["samples"]])["transform_ms"] for row in synthetic["results"]}
    points = native_points(native)
    fast = average([p for p in points if p["semantic_heads"] == 0])
    mixed = average([p for p in points if p["semantic_heads"] > 0])
    counts = trajectory_counts(trajectory)
    nine_scalar = []
    for capture in scalar_semantic["results"]:
        point = capture["variants"]["old"]
        if point.get("finite_all") is not True or point["admission"] != 0:
            raise ValueError("invalid old scalar semantic proxy")
        nine_scalar.append({stage: number(point["stages_ms"][stage]["median"]) for stage in STAGES})
    if len(nine_scalar) != 9:
        raise ValueError("requires all nine scalar semantic costs")
    scalar_cost = average(nine_scalar)
    measured = {count: average([p for p in points if p["semantic_heads"] == count]) for count in {p["semantic_heads"] for p in points}}
    worst_measured = max(measured.values(), key=lambda point: sum(point.values()))
    known, unknown = [], []
    for count in counts:
        if count in measured:
            known.append(measured[count])
        else:
            unknown.append(count)
    normal = [r for r in budget["recommended_by_margin"] if r["numeric_policy"] == "normal"]
    output = dict(kind="conditional isolated component cost model, never a generated-video timing",
        configuration=config, recommended_by_margin=budget["recommended_by_margin"],
        measured_real_points=points, real_sensitivity=[], trajectory_sensitivity=[],
        qualification=dict(raw_passed=sum(p["raw_passed"] for p in points),
            prepared_lse_passed=sum(p["prepared_lse_passed"] for p in points), total=9),
        trajectory=dict(invocations=400, mixed_invocations=sum(c > 0 for c in counts),
            candidate_semantic_head_count_histogram={str(c): counts.count(c) for c in sorted(set(counts))},
            total_semantic_heads=sum(counts), total_heads=400*56,
            scope="observed Eros/Comfy candidate classification, not yet a tela W8A16 trajectory or quality proof",
            unmeasured_mixture_invocations=len(unknown)), phase2d_recommended=False)
    for row in normal:
        if row["attention_length"] != 30801:
            continue
        for fraction in config["mixed_invocation_sensitivity"]:
            if isinstance(fraction, bool) or not 0 <= fraction <= 1:
                raise ValueError("invalid invocation sensitivity")
            stages = {stage: fast[stage]*(1-fraction)+mixed[stage]*fraction for stage in STAGES}
            point = refit(row, stages, 400, transform[30801])
            point.update(mixed_fraction_assumed=fraction,
                mixture="measured mean of actual mixed invocations; no linear head-fraction timing assumption")
            output["real_sensitivity"].append(point)
        equal = refit(row, average(points), 400, transform[30801])
        equal.update(mixed_fraction_assumed=3/9, mixture="nine representative captures equally weighted; not trajectory frequency")
        output["real_sensitivity"].append(equal)
        if not unknown:
            point = refit(row, average(known), 400, transform[30801])
            point.update(mixture="observed 400 candidate counts, matched whole-invocation cost buckets; same-count interpolation across blocks remains an estimate")
            output["trajectory_sensitivity"].append(point)
        else:
            for name, assumed in (("fast_cost_for_unknown", fast),
                    ("worst_measured_mixed_cost_for_unknown", worst_measured),
                    ("old_scalar_semantic_proxy_for_unknown", scalar_cost)):
                point = refit(row, average(known+[assumed]*len(unknown)), 400, transform[30801])
                point.update(mixture=name, unknown_invocations=len(unknown), unmeasured=True,
                    limitation="cost sensitivity only; not measured upper/lower bounds and no head-linear scaling")
                output["trajectory_sensitivity"].append(point)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("scripts/volta/phase-2c.3-input.json"))
    parser.add_argument("--output", type=Path, default=Path("docs/volta/benchmarks/phase-2c.3-model.json"))
    args = parser.parse_args()
    config = json.loads(args.input.read_text())
    old_cfg = json.loads(Path(config["policy_model_input"]).read_text())
    names = ("gemm", "previous", "base", "comparison", "previous_budget", "numeric_comparison")
    paths = {name: Path(old_cfg[name]) for name in names}
    for name in ("synthetic", "native", "trajectory", "scalar_semantic"):
        paths[name] = Path(config[name])
    data = {name: json.loads(path.read_text()) for name, path in paths.items()}
    result = calculate(config, **{name: data[name] for name in ("synthetic", "native", "trajectory", "scalar_semantic")},
        base_data=dict(config=old_cfg, data={name: data[name] for name in names}))
    result["input_sha256"] = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    result["configuration_sha256"] = hashlib.sha256(args.input.read_bytes()).hexdigest()
    result["policy_configuration_sha256"] = hashlib.sha256(Path(config["policy_model_input"]).read_bytes()).hexdigest()
    result["source_sha256"] = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ("phase2c3_model.py", "phase2c2_model.py", "phase2c1_model.py", "phase2b_rework_model.py",
                     "phase2b5_model.py", "performance_model.py", "report_io.py")}
    write_rows(args.output, result, ARRAYS)


if __name__ == "__main__":
    main()
