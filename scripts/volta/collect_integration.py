#!/usr/bin/env python3
"""Publish bounded Phase2D summaries; sampled tensor values stay in ignored builds."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import struct


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compact(report):
    result = copy.deepcopy(report)
    if result.get("completed") is not True:
        raise ValueError("incomplete report")
    for row in result["results"]:
        bits = row.pop("verification_bits", None)
        if row["legal"]:
            if bits is None or len(bits) != 800:
                raise ValueError("all 50 consumed-weight samples required")
            row["verification_sha256"] = hashlib.sha256(struct.pack("<800I", *bits)).hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("build-volta-integration/results"))
    parser.add_argument("--output", type=Path, default=Path("docs/volta/benchmarks"))
    args = parser.parse_args()
    names = {"blocks": "blocks-final", "sequence": "sequence", "shapes": "shapes",
             "streaming": "streaming-final", "representative": "representative"}
    raw_hashes = {}
    for name, source in names.items():
        path = args.results / f"{source}.json"
        data = json.loads(path.read_text())
        if name in ("streaming", "representative"):
            data = compact(data)
        if name == "representative":
            extra_path = args.results / "representative-pinned1.json"
            extra = compact(json.loads(extra_path.read_text()))
            base = next(r for r in data["results"] if r["resident"] == 50)
            extra_base = next(r for r in extra["results"] if r["resident"] == 50)
            if base["verification_sha256"] != extra_base["verification_sha256"]:
                raise ValueError("separate pinned1 run has different resident output")
            data["additional_baseline"] = extra_base
            for row in extra["results"]:
                if row["resident"] != 50:
                    row["comparison_baseline"] = "additional_baseline"
                    data["results"].append(row)
            raw_hashes[str(extra_path)] = digest(extra_path)
        raw_hashes[str(path)] = digest(path)
        data["raw_sha256"] = digest(path)
        (args.output / f"phase-2d-{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    for name in ("cupti-pinned1", "cupti-pinned2", "cupti-staged2", "memory", "stream-memory"):
        path = args.results / f"{name}.json"
        data = json.loads(path.read_text())
        raw_hashes[str(path)] = digest(path)
        (args.output / f"phase-2d-{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    manifest = json.loads((args.results / "provenance.json").read_text())
    manifest["raw_artifacts_sha256"] = raw_hashes
    manifest["published_artifacts_sha256"] = {p.name: digest(p) for p in sorted(args.output.glob("phase-2d-*.json"))
                                             if p.name not in ("phase-2d-manifest.json", "phase-2d-model.json")}
    (args.output / "phase-2d-manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
