#!/usr/bin/env python3
"""Derived targets and conditional ratios; never labels an estimate a measured speedup."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import performance_model as pm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("scripts/volta/phase-2a-input.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = json.loads(args.input.read_text())
    data = pm.validate(raw)
    rows = []
    for result in pm.calculate(raw)["results"]:
        if result["scenario"] != "standard":
            continue
        non_attention = result["total_s"] - result["stages"]["attention_s"]
        baseline = data["workloads"][result["workload"]]["comfy_total_s"]
        targets = []
        for seconds in [500, 600]:
            remaining = seconds - non_attention
            targets.append(dict(target_s=seconds,
                required_attention_peak_fraction=(result["attention_pflops"] * 1e15 / (remaining * 112e12)) if remaining > 0 else None,
                required_effective_sparse_work_fraction=(.8 * ((seconds - non_attention - 30) / result["stages"]["attention_s"] - .25) / .75),
                note="Necessary compute-only efficiency, ignores new bandwidth/other bottlenecks. Sparse assumes eta=.8,2/8 dense warmup,30s total overhead; f is executed work, not top-k."))
        rows.append(dict(workload=result["workload"], backend=result["backend"], total_s=result["total_s"],
                         non_attention_s=non_attention, attention_s=result["stages"]["attention_s"],
                         baseline_s=baseline, conditional_cost_ratio=baseline / result["total_s"] if baseline else None,
                         baseline_for_2x_s=2 * result["total_s"], targets=targets,
                         quality="unverified; cost ratio only, not measured or quality-matched speedup"))
    args.output.write_text(json.dumps(dict(kind="estimate", input=str(args.input), results=rows), ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
