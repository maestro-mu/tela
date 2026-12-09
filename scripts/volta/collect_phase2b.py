#!/usr/bin/env python3
"""Collect only the dedicated Phase 2B test artifacts, never service histories."""

import argparse
import hashlib
import json
from pathlib import Path


def collect(results):
    cases = []
    names = ["final-2049.jsonl", "final-30801.jsonl", "final-34457.jsonl"]
    for index, name in enumerate(names):
        text = (results / name).read_text()
        if not text.endswith("volta_leaf ok\n"):
            raise ValueError(f"incomplete or failed leaf run: {name}")
        for line in text.splitlines():
            if line.startswith("{"):
                row = json.loads(line)
                if index == 0 or row.get("m", 0) >= 2049:
                    cases.append(row)
    tools = {}
    for tool, expected in [("memcheck", "ERROR SUMMARY: 0 errors"),
                           ("racecheck", "RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)"),
                           ("synccheck", "ERROR SUMMARY: 0 errors")]:
        text = (results / f"{tool}.log").read_text()
        if expected not in text:
            raise ValueError(f"sanitizer did not complete cleanly: {tool}")
        tools[tool] = dict(passed=True, summary=expected, sha256=hashlib.sha256(text.encode()).hexdigest())
    mutations = [json.loads((results / f"mutation-{kind}.json").read_text()) for kind in ["widen", "round", "sum"]]
    if not all(row["detected"] for row in mutations):
        raise ValueError("mutation escaped")
    memory = json.loads((results / "profile-mem.json").read_text())
    if not memory["passed"]:
        raise ValueError("memory profile failed")
    return dict(status="passed", environment=json.loads((results / "environment.json").read_text()),
                cases=cases, sanitisers=tools, mutations=mutations, memory=memory,
                logs_sha256={name:hashlib.sha256((results / name).read_bytes()).hexdigest() for name in names},
                timing="CUDA event median; wall mean includes end-event sync. Trace is one additional warm call, not its own median.",
                oracle="All BF16 encodings and RNE boundaries, identity GEMM; small full oracle; production all-output finite plus 3x3 full-K samples")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("docs/volta/benchmarks/phase-2b-leaf.json"))
    args = parser.parse_args()
    args.output.write_text(json.dumps(collect(args.results), ensure_ascii=False, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
