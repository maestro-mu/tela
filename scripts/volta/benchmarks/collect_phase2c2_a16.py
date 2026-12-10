#!/usr/bin/env python3
"""Publish bounded A16 summaries; keep full row/column tables in the build tree."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def distribution(records, key):
    values = sorted(item["error"]["relative_l2"] for item in records if item["error"]["finite"])
    worst = max(records, key=lambda item: (not item["error"]["finite"], item["error"]["relative_l2"]))
    at = (len(values) - 1) * .99
    low = int(at)
    p99 = values[low] + (values[min(low + 1, len(values) - 1)] - values[low]) * (at - low) if values else None
    return dict(count=len(records), finite_count=len(values), max_relative_l2=max(values) if values else None,
                p99_relative_l2=p99, median_relative_l2=statistics.median(values) if values else None,
                worst_source_id=worst[key], worst_error=worst["error"])


def timing(rounds):
    return dict(round_medians_ms=[item["event_ms"]["median"] for item in rounds],
                median_ms=statistics.median(item["event_ms"]["median"] for item in rounds),
                min_ms=min(item["event_ms"]["min"] for item in rounds),
                max_ms=max(item["event_ms"]["max"] for item in rounds),
                wall_median_ms=statistics.median(item["wall_ms"]["median"] for item in rounds),
                peak_allocated_bytes=max(item["peak_allocated_bytes"] for item in rounds),
                host_rss_max_kib=max(item["host_rss_max_kib"] for item in rounds),
                repeats_per_round=[item["event_ms"]["count"] for item in rounds])


def compact(record):
    selected = {key: value for key, value in record.items() if key not in {
        "rows", "columns", "warm_timing", "cold_timing", "weight_prepare_timing"}}
    selected["row_distribution"] = distribution(record["rows"], "source_row")
    selected["column_distribution"] = distribution(record["columns"], "source_column")
    for key in ("warm_timing", "cold_timing", "weight_prepare_timing"):
        if key in record:
            selected[key] = timing(record[key])
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    raw = json.loads(args.input.read_text())
    if raw.get("w8_case_count") != 72 or raw.get("w16_case_count") != 12:
        raise ValueError("refuse incomplete capture evaluation")
    out = {key: value for key, value in raw.items() if key not in {"results", "w16_fixed_input_proxy", "environment"}}
    environment = raw["environment"]
    out["environment"] = {key: value for key, value in environment.items() if key != "script_sha256"}
    out["raw_sha256"] = digest(args.input)
    out["raw_location"] = "build-volta-numeric/results/a16-real.json; full row/column tables are not committed"
    out["evaluator_sha256"] = digest(Path(__file__).with_name("phase2c2_a16.py"))
    out["collector_sha256"] = digest(__file__)
    if args.log:
        out["log_sha256"] = digest(args.log)
    out["results"] = [compact(record) for record in raw["results"]]
    out["w16_fixed_input_proxy"] = [compact(record) for record in raw["w16_fixed_input_proxy"]]
    if "baseline_rejection" in out:
        out["baseline_rejection"] = dict(out["baseline_rejection"],
            failed_case=compact(out["baseline_rejection"]["failed_case"]))
    out["w8_native_accepted"] = sum(record["status"] == 0 and record["full_output"]["finite"] for record in raw["results"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
