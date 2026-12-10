#!/usr/bin/env python3
"""Measured caller and DMA evidence over the preserved Phase2C.3 cost sensitivities."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

GIB = 1 << 30
NONATTENTION = ("norm1", "qkv", "out_gate", "mlp_gate")
LOCAL_GATES = ("norm1", "qkv", "out_projection_local", "gate_residual_local", "mlp_gate_residual_local")
MIXTURES = ("fast_cost_for_unknown", "worst_measured_mixed_cost_for_unknown", "old_scalar_semantic_proxy_for_unknown")


def positive(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError("requires finite positive measured cost")
    return value


def caller_costs(report, require_oracle=True):
    if report.get("completed") is not True:
        raise ValueError("incomplete caller measurement")
    result = {}
    for row in report["results"]:
        if (row.get("finite_all") is not True or row.get("graph_bit_exact") is not True or
                not row["status"]["ok"] or not row["replay_status"]["ok"] or
                not row["two_block_sequence"]["ok"] or not row["two_block_finite"]["finite"]):
            raise ValueError("unqualified caller output/replay")
        if require_oracle and row["rows"] == 30801:
            gates = row.get("long_fp64", {})
            if not gates.get("local_gates_passed") or not all(gates[name]["passed"] for name in LOCAL_GATES):
                raise ValueError("local numerical failure cannot be deferred as Attention raw error")
        if row["rows"] <= 129:
            if require_oracle and not row.get("fp64_final", {}).get("passed"):
                raise ValueError("small block oracle required")
            continue
        point = result.setdefault(row["rows"], dict(samples=[], attention=[], arena_bytes=row["arena_bytes"], blocks=[]))
        if point["arena_bytes"] != row["arena_bytes"]:
            raise ValueError("same-shape carve mismatch")
        point["blocks"].append(row["block"])
        for sample in row["stage_samples_ms"]:
            point["samples"].append(sum(positive(sample[name]) for name in NONATTENTION))
            point["attention"].append(positive(sample["attention"]))
    if require_oracle and sorted(result.get(30801, {}).get("blocks", [])) != [0, 24, 49]:
        raise ValueError("all three representative long blocks required")
    return result


def refit(row, milliseconds, count):
    stages = dict(row["stages"])
    main = positive(row["main_projection_cold_ms"]) * count / 1000
    # Preserved old formula: (1-f)*main + f*fp32 + .03*fp32.
    fallback = row["fallback_fraction_assumed"]
    if not 0 <= fallback <= 1:
        raise ValueError("invalid legacy fallback fraction")
    fp32 = (stages["gemm_s"] - (1 - fallback) * main) / (fallback + .03)
    fixed = .03 * fp32
    old_fallback = fallback * (fp32 - main)
    if fixed < 0 or old_fallback < -1e-8:
        raise ValueError("fixed projection decomposition failed")
    removed = main + old_fallback + sum(stages[name] for name in ("normalization_s", "other_s", "integration_reserve_s", "conversion_s"))
    stages["gemm_s"] = 0
    stages["fixed_projection_estimate_s"] = max(0, fixed)
    for name in ("normalization_s", "other_s", "integration_reserve_s", "conversion_s"):
        stages[name] = 0
    stages["caller_nonattention_s"] = count * positive(milliseconds) / 1000
    result = dict(workload=row["workload"], scenario=row["scenario"], attention_length=row["attention_length"],
        mixture=row.get("mixture"), numeric_policy=row["numeric_policy"], chunk=row["chunk"], stages=stages,
        total_s=sum(stages.values()), legacy_main_gemm_fallback_removed_s=old_fallback,
        fixed_projection_measurement="unmeasured legacy 3% FP32 estimate; retained separately",
        transfer_measurement="resident50: zero DMA" if row["workload"] == "practical-141" else
            "legacy transfer assumption retained for other lengths; not measured full sampler",
        previous_capacity_estimate={k: row[k] for k in ("resident_blocks", "peak_gib", "margin_gib")},
        actual_capacity="see separate capacity sensitivity, not previous estimate")
    result["total_excluding_load_s"] = result["total_s"] - stages["load_configure_s"]
    result.update(caller_delta_s=stages["caller_nonattention_s"] - removed,
        previous_total_s=row["total_s"], target_600_gap_s=result["total_s"] - 600, target_500_gap_s=result["total_s"] - 500,
        conditional_comfy_141_ratio=1569.344 / result["total_s"] if row["workload"] == "practical-141" else None,
        conditional_comfy_158_ratio=1939.469 / result["total_s"] if row["workload"] == "practical-158" else None,
        generated_timing=False, quality_validated=False, full_engine_capacity_validated=False)
    return result


def schedules(report):
    if report.get("completed") is not True:
        raise ValueError("incomplete weight schedule")
    output = []
    for row in report["results"]:
        if not row["legal"]:
            output.append({k: row[k] for k in ("plan", "resident", "slots", "margin_gib", "required_bytes", "available_bytes", "legal")})
            continue
        if not row["trials"] or any([e["block"] for e in t["timeline"]] != list(range(50)) for t in row["trials"]):
            raise ValueError("nonempty measured schedule required")
        if any(t["status"] for t in row["trials"]) or (row["resident"] < 50 and row.get("sampled_weight_identity_to_resident") is not True):
            raise ValueError("finite outputs do not prove streamed weight identity")
        costs, gaps, stream_intervals = [], [], []
        for trial in row["trials"]:
            costs.append(positive(trial["event_ms"]))
            previous = 0
            gap = 0
            for entry in trial["timeline"]:
                gap += max(0, entry["ready_ms"] - previous)
                previous = entry["done_ms"]
            gaps.append(gap)
            stream_intervals.append(trial["copy_ms"])
        output.append(dict(plan=row["plan"], legal=True, resident=row["resident"], slots=row["slots"], source_mode=row["source_mode"],
            margin_gib=row["margin_gib"], owned_gib=row["required_bytes"] / GIB, event_ms=statistics.median(costs),
            event_range_ms=[min(costs), max(costs)], submission_and_wait_gap_ms=statistics.median(gaps),
            copy_stream_interval_ms=statistics.median(stream_intervals), pure_dma_claim=False,
            pinned_gib=row["process_pinned_bytes"] / GIB, host_peak_rss_gib=row["host"]["max_rss_kib"] / (1 << 20)))
        output[-1]["comparison_baseline"] = row.get("comparison_baseline", "primary")
    return output


def capacity(points, report, config):
    full = next(r for r in report["results"] if r["legal"] and r["resident"] == 50)
    per_block = max(r["ring_bytes"] // r["slots"] for r in report["results"] if r["legal"] and r["resident"] < 50)
    if full["resident_bytes"] != per_block * 50:
        raise ValueError("capacity model requires measured uniform block spans")
    usable_owned = full["required_bytes"] + full["free_live_bytes"]
    output = []
    for length, point in sorted(points.items()):
        control = length * (192 * 2 + 4) + 3 * 6 * config["hidden"] * 4
        fixed = full["nonblock_bytes"] + point["arena_bytes"] + length * config["hidden"] * 4 + control
        for margin in config["margins_gib"]:
            for extra in config["unconnected_sampler_extra_gib"]:
                limit = usable_owned - (margin + extra) * GIB
                legal = [(resident, fixed + resident * per_block + (2 * per_block if resident < 50 else 0))
                         for resident in range(50, -1, -1)]
                match = next(((r, n) for r, n in legal if n <= limit), None)
                output.append(dict(rows=length, margin_gib=margin, unconnected_extra_assumed_gib=extra,
                    resident=match[0] if match else None, owned_gib=match[1] / GIB if match else None,
                    legal=match is not None, ring_slots=0 if match and match[0] == 50 else 2,
                    measurement="actual carve/span/free-memory anchor; extra sampler bytes are assumptions; not full engine fit"))
    return output


def transfer_sensitivity(rows, budgets, additional_baseline=None):
    primary = next(r for r in rows if r["legal"] and r["resident"] == 50)
    result = []
    for row in rows:
        if not row["legal"]:
            continue
        baseline = additional_baseline if row["comparison_baseline"] == "additional_baseline" else primary
        if baseline is None:
            raise ValueError("matched residency baseline required")
        delta = (row["event_ms"] - baseline["event_ms"]) / 1000
        gap = (row["submission_and_wait_gap_ms"] - baseline["submission_and_wait_gap_ms"]) / 1000
        result.append(dict(resident=row["resident"], slots=row["slots"], source_mode=row["source_mode"],
            schedule_event_delta_s=delta, schedule_submission_wait_delta_s=gap,
            conditional_eight_schedules_delta_s=8 * delta,
            conditional_practical141_s=[b["total_s"] + 8 * delta for b in budgets],
            scope="same L30801 reset-block0 schedule, two repeats in separate processes; signed delta includes contention/clock variation; eight repeats are sensitivity only, not full trajectory; gap is not all contention"))
    return result


def calculate(config, previous, blocks, shapes, streaming, representative, profiles):
    if config["schema_version"] != 1 or config["invocations"] != 400:
        raise ValueError("unsupported conditional budget schema")
    points = caller_costs(blocks)
    extra = caller_costs(shapes, False)
    if points.keys() & extra.keys():
        raise ValueError("timing-only shape must not replace an oracle-qualified point")
    points.update(extra)
    budgets = []
    for label, mixture, choose in zip(("optimistic", "standard", "pessimistic"), MIXTURES, (min, statistics.median, max)):
        old = next(r for r in previous["trajectory_sensitivity"] if r["workload"] == "practical-141" and
                   r["scenario"] == "standard" and r["margin_gib"] == 1 and r["mixture"] == mixture)
        row = refit(old, choose(points[30801]["samples"]), config["invocations"])
        row["cost_sensitivity"] = label
        attention_old = sum(old["stages"][name] for name in ("attention_s", "attention_prepare_s", "attention_output_conversion_s"))
        row["reinterpreted_attention_all_fast_proxy_s"] = row["total_s"] - attention_old + config["invocations"] * min(points[30801]["attention"]) / 1000
        row["reinterpreted_attention_all_slowest_proxy_s"] = row["total_s"] - attention_old + config["invocations"] * max(points[30801]["attention"]) / 1000
        budgets.append(row)
    others = []
    for old in previous["recommended_by_margin"]:
        if old["scenario"] == "standard" and old["numeric_policy"] == "normal" and old["margin_gib"] == 1 and old["workload"] != "practical-141":
            point = points[old["attention_length"]]
            others.append(refit(old, statistics.median(point["samples"]), config["invocations"]))
    if len(profiles) != 3 or {(int(p["command"][6]), int(p["command"][5])) for p in profiles} != {(1, 1), (1, 2), (2, 2)}:
        raise ValueError("all three required DMA profiles must be present")
    for profile in profiles:
        if not 0 <= profile["h2d_overlap_fraction"] <= 1 or profile["kernel_count"] <= 0 or profile["steady_h2d_count"] <= 0:
            raise ValueError("actual CUPTI copy/kernel measurements required")
    representative_rows = schedules(representative)
    additional_baseline = schedules(dict(completed=True, results=[representative["additional_baseline"]]))[0]
    return dict(schema_version=1, kind="conditional measured-caller budget; no generation or quality claim",
        practical141=budgets, other_workloads=others, capacity=capacity(points, streaming, config),
        projection_schedules=schedules(streaming), representative_schedules=representative_rows,
        transfer_sensitivity=transfer_sensitivity(representative_rows, budgets, additional_baseline),
        measured_dma=profiles, caller_points=points, original_raw_row_lse_status="approved deferral; unchanged failures",
        official_oracle="Not run on unsupported modern hardware; mathematical tests are not official fixtures",
        phase3_started=False, full_model_measured=False, assumptions=config["assumptions"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("scripts/volta/phase-2d-input.json"))
    parser.add_argument("--output", type=Path, default=Path("docs/volta/benchmarks/phase-2d-model.json"))
    args = parser.parse_args()
    config = json.loads(args.input.read_text())
    paths = {name: Path(config[name]) for name in ("previous", "blocks", "shapes", "streaming", "representative")}
    data = {name: json.loads(path.read_text()) for name, path in paths.items()}
    profiles = [json.loads(Path(path).read_text()) for path in config["profiles"]]
    result = calculate(config, **data, profiles=profiles)
    result["input_sha256"] = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    result["configuration_sha256"] = hashlib.sha256(args.input.read_bytes()).hexdigest()
    result["source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
