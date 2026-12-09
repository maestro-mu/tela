#!/usr/bin/env python3
"""Publish a compact manifest for an explicit benchmark request, never global history."""

import argparse
import csv
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import statistics


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, default=Path("build-volta-probe/results/comfy-metrics.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--telemetry", type=Path, default=Path("build-volta-probe/results/telemetry.csv"))
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    prompt_id = request["prompt_id"]
    all_events = [json.loads(line) for line in args.metrics.read_text().splitlines()]
    nodes = [e for e in all_events if e.get("prompt_id") == prompt_id and e["event"] == "node_end"]
    starts = [e for e in all_events if e.get("prompt_id") == prompt_id and e["event"] == "node_start"]
    begin, end = min(e["monotonic"] for e in starts), max(e["monotonic"] for e in nodes)
    forwards = [e for e in all_events if begin <= e["monotonic"] <= end and e["event"] in {"forward_start", "forward_end", "sampler"}]
    messages = request["history"]["status"]["messages"]
    output = {k: v for k, v in request.items() if k != "history"}
    output.update(server_execution_s=(messages[-1][1]["timestamp"] - messages[0][1]["timestamp"]) / 1000,
                  request_start_timestamp_ms=messages[0][1]["timestamp"],
                  request_end_timestamp_ms=messages[-1][1]["timestamp"],
                  cache_hit_nodes=[node for name, event in messages if name == "execution_cached" for node in event["nodes"]],
                  status=request["history"]["status"]["status_str"], nodes=nodes, forwards=forwards,
                  outputs=request["history"]["outputs"],
                  comfy_sha=subprocess.check_output(["git", "-C", str(Path.home() / "ComfyUI"), "rev-parse", "HEAD"], text=True).strip(),
                  source_hashes={p.name: digest(p) for p in [Path(__file__), Path(__file__).with_name("comfy_baseline.py"), Path(__file__).parent / "comfy_metrics/__init__.py"]},
                  timing_scope="Instrumented per-node/forward stream synchronization; node time excludes quality-stat readback; request wall includes polling (<=2s) and quality checks; server_execution_s uses own request timestamps.",
                  cache="--cache-none, no skipped inference nodes; OS pagecache uncontrolled/warm after smoke; new loader nodes, dynamic VRAM cache may retain pages",
                  quality_scope="Comfy-only finite/range/motion/audio checks; tela quality equivalence unverified")
    if args.telemetry.exists():
        with args.telemetry.open() as stream:
            samples = []
            for row in csv.DictReader(stream):
                zone = datetime.datetime.now().astimezone().tzinfo
                stamp = datetime.datetime.strptime(row["timestamp"].strip(), "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=zone).timestamp() * 1000
                if output["request_start_timestamp_ms"] <= stamp <= output["request_end_timestamp_ms"]:
                    samples.append(row)
        output["gpu_telemetry"] = dict(samples=len(samples), scope=f"1Hz total GPU including unchanged idle services; nvidia-smi host timestamps {zone}")
        for key in samples[0] if samples else []:
            if key != "timestamp":
                values = [float(row[key].strip().split()[0]) for row in samples]
                output["gpu_telemetry"][key.strip()] = dict(min=min(values), median=statistics.median(values), max=max(values))
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
