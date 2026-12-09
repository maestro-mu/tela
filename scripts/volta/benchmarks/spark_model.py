#!/usr/bin/env python3
"""Spark tile-work sensitivity; all routing costs/efficiencies remain estimates."""

import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import performance_model as pm


def tile_work(rows, video_rows, keep):
    tiles = math.ceil(rows / 64)
    sparse = video_rows // 64
    dense = tiles - sparse
    selected = min(sparse - 1, max(1, round(keep * sparse)))
    selected_pairs = sparse * (selected + dense) + dense * tiles
    # Each nonempty group of 64 summary vectors executes a full QK/PV tile.
    summary_pairs_max = sparse * math.ceil(sparse / 64)
    return dict(tiles=tiles, sparse_tiles=sparse, dense_tiles=dense, selected=selected,
                selected_tile_pairs=selected_pairs, summary_pairs_max=summary_pairs_max,
                full_tile_pairs=tiles**2,
                work_fraction_upper=(selected_pairs + summary_pairs_max) / tiles**2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).resolve().parents[1] / "phase-2a-input.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = [r for r in pm.calculate(json.loads(args.input.read_text()))["results"]
               if r["scenario"] == "standard" and r["backend"] == "initial"]
    output = dict(kind="estimate", formula="non_attention + dense_attention*(warmup + (1-warmup)*effective_work/relative_efficiency) + overhead_s",
                  dense_warmup_forwards=2, sparse_relative_efficiency=.8,
                  note="Upper-bound tile arithmetic, not measured Spark time or quality. Overhead is full-render aggregate.", workloads={})
    for result in results:
        shape = result["shapes"][0]
        total, attention = result["total_s"], result["stages"]["attention_s"]
        warmup = math.ceil(.2 * result["forward_count"]) / result["forward_count"]
        points = []
        for work in [1, .75, .5, .25]:
            for overhead in [10, 30, 100]:
                sparse = attention * (warmup + (1 - warmup) * work / .8) + overhead
                points.append(dict(effective_work=work, overhead_s=overhead, attention_s=sparse,
                                   total_s=total - attention + sparse,
                                   faster_than_dense=sparse < attention,
                                   break_even_overhead_s=attention * (1 - warmup) * (1 - work / .8)))
        output["workloads"][result["workload"]] = dict(
            dense_total_s=total, dense_attention_s=attention,
            tile_work=[dict(keep=keep, **tile_work(shape["k"], shape["video"], keep)) for keep in [1, .75, .5, .25]],
            sensitivity=points)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
