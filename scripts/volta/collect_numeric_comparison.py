#!/usr/bin/env python3
"""Publish bounded comparison evidence while retaining every failing head and source row."""
import argparse
import copy
import json
from pathlib import Path
import statistics

from collect_numeric import compact_head, digest
from report_io import write_rows


def output_passed(error, peak, prepared):
    return (error["finite"] and not error["failing_rows"] and
        (error["relative_l2"] <= .004 or error["max_abs"] <= 1e-6) and
        error["max_abs"] <= (.002 if prepared else .004)*max(1., peak))


def compact(head):
    source = copy.deepcopy(head)
    original = source["prepared_kernel"]
    lse_errors, lse_bars = original["lse_row_abs"], original["lse_row_bar"]
    worst = sorted(range(len(lse_errors)), key=lambda i: lse_errors[i]/lse_bars[i], reverse=True)
    lse = [dict(row=head["rows"][i], error=lse_errors[i], bar=lse_bars[i],
        reference=original["reference_lse"][i], actual=original["actual_lse"][i]) for i in worst[:8]]
    source["raw"], source["prepared"] = source.pop("raw_strict"), source.pop("prepared_kernel")
    result = compact_head(source)
    result["raw_strict"], result["prepared_kernel"] = result.pop("raw"), result.pop("prepared")
    kernel = result["prepared_kernel"]
    kernel["failing_lse_source_rows"] = [head["rows"][i] for i in range(len(lse_errors)) if lse_errors[i] > lse_bars[i]]
    kernel["worst_lse_rows"] = lse
    for key in ("reference_lse", "actual_lse", "lse_row_bar"):
        kernel.pop(key)
    compare = result["bf16_qkv_comparison"]
    arrays = {key: compare.pop(key) for key in list(compare) if key.startswith("row_")}
    passed = compare.pop("rows_passed")
    compare["row_count"] = len(passed)
    compare["failing_source_rows"] = [head["rows"][i] for i in compare["failing_row_indices"]]
    order = sorted(range(len(passed)), key=lambda i: arrays["row_native_relative_l2"][i], reverse=True)
    compare["worst_rows"] = [dict(row=head["rows"][i], passed=passed[i],
        **{key.removeprefix("row_"): value[i] for key, value in arrays.items()}) for i in order[:8]]
    compare["median_row_native_relative_l2"] = statistics.median(arrays["row_native_relative_l2"])
    compare["max_row_native_relative_l2"] = max(arrays["row_native_relative_l2"])
    compare["max_row_bf16_qkv_relative_l2"] = max(arrays["row_bf16_qkv_relative_l2"])
    result["prepared_output_passed"] = output_passed(head["prepared_kernel"], head["v_peak"], True)
    result["bf16_comparison_output_passed"] = head["bf16_qkv_comparison"]["head_passed"] and all(passed)
    return result


def collect(raw):
    report = copy.deepcopy(raw)
    if len(report["results"]) != 9 or {(r["step"], r["block"]) for r in report["results"]} != {(s, b) for s in (0, 3, 7) for b in (0, 24, 49)}:
        raise ValueError("comparison evidence must retain all nine captures")
    for capture in report["results"]:
        capture["heads"] = [compact(head) for head in capture["heads"]]
        capture["prepared_output_passed"] = all(h["prepared_output_passed"] for h in capture["heads"])
        capture["prepared_lse_passed"] = all(h["prepared_kernel"]["lse_passed"] for h in capture["heads"])
        capture["bf16_comparison_output_passed"] = all(h["bf16_comparison_output_passed"] for h in capture["heads"])
        capture["bf16_comparison_output_and_raw_lse_passed"] = all(h["bf16_qkv_comparison"]["passed"] for h in capture["heads"])
        if capture["fp32_sdpa"]:
            for head in capture["fp32_sdpa"]["heads"]:
                relative, absolute = head.pop("row_relative_l2"), head.pop("row_max_abs")
                order = sorted(range(len(relative)), key=lambda i: relative[i], reverse=True)
                head["row_distribution"] = dict(count=len(relative), median_relative_l2=statistics.median(relative),
                    max_relative_l2=max(relative), max_abs=max(absolute))
                head["worst_rows"] = [dict(row=head["rows"][i], relative_l2=relative[i], max_abs=absolute[i]) for i in order[:8]]
    report["gate_counts"] = {key: sum(c[key] for c in report["results"]) for key in
        ("raw_strict_passed", "prepared_output_passed", "prepared_lse_passed", "bf16_comparison_output_passed",
         "bf16_comparison_output_and_raw_lse_passed", "comparison_passed")}
    report["prepared_lse_head_failures"] = sum(not h["prepared_kernel"]["lse_passed"] for c in report["results"] for h in c["heads"])
    report["prepared_lse_row_failures"] = sum(len(h["prepared_kernel"]["failing_lse_source_rows"]) for c in report["results"] for h in c["heads"])
    groups = [h["bf16_qkv_comparison"]["head_passed"] for c in report["results"] for h in c["heads"]]
    report["bf16_comparison_head_groups"] = dict(total=len(groups), passed=sum(groups), failed=sum(not p for p in groups),
        row_failures=sum(len(h["bf16_qkv_comparison"]["failing_source_rows"]) for c in report["results"] for h in c["heads"]),
        heads_with_row_failures=sum(bool(h["bf16_qkv_comparison"]["failing_source_rows"]) for c in report["results"] for h in c["heads"]),
        scope="head-group L2 and max-abs only; independently required per-row failures are separate")
    report["published_scope"] = "all captures/heads retained; worst8 row details and all failing source-row IDs; complete arrays remain in raw build JSON"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("build-volta-numeric/results/attention-comparison.json"))
    parser.add_argument("--output", type=Path, default=Path("docs/volta/benchmarks/phase-2c.2-comparison.json"))
    args = parser.parse_args()
    raw = json.loads(args.input.read_text())
    contract = Path(raw["contract_file"])
    if digest(contract) != raw["contract_sha256"]:
        raise ValueError("prefrozen contract hash mismatch")
    report = collect(raw)
    report.update(raw_sha256=digest(args.input), raw_bytes=args.input.stat().st_size,
        prefrozen_contract=json.loads(contract.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_rows(args.output, report, ("results",))


if __name__ == "__main__":
    main()
