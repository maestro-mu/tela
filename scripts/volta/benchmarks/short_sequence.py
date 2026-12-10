#!/usr/bin/env python3
"""Two consecutive production blocks; fixed public values, synthetic boundary metadata."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from common import environment, measure, save
from compare_gemm import metrics, rotation
from integration import Block, MODEL_SHA256, make_rope
from phase2c2_a16 import digest, finite_scan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if digest(args.model) != MODEL_SHA256:
        raise ValueError("fixed public original Ref2VA checkpoint required")
    capture = Path("build-volta-numeric/activation/gemm-step0-block0-qkv.pt")
    baseline = json.loads(Path("docs/volta/benchmarks/phase-2c.2-a16.json").read_text())
    capture_hash = digest(capture)
    if capture_hash != next(row["source_sha256"] for row in baseline["results"] if row["source_file"] == capture.name):
        raise ValueError("fixed captured activation hash mismatch")
    payload = torch.load(capture, map_location="cpu", weights_only=True)
    result = dict(environment=environment(), model_sha256=MODEL_SHA256, capture_sha256=capture_hash, blocks=[0, 1], results=[],
        scope="consecutive native block0->1; captured Eros linear input reinterpreted residual, zero curve/bias modulation, synthetic positions; not captured actual block boundary or full DiT")
    with safe_open(args.model, framework="pt", device="cpu") as model:
        for rows in (17, 30801):
            x = payload["full_x"][:rows].cuda()
            mods = torch.zeros(rows, device="cuda", dtype=torch.int32)
            for begin, end, name in payload["segments"]:
                mods[begin:min(end, rows)] = dict(text=1, audio=2, video=0)[name]
            rope = make_rope(rows)
            tables = [model.get_tensor(f"blocks.{b}.adaln_proj.linear.bias").float().cuda().reshape(3, 6, 5376) for b in (0, 1)]
            blocks = []
            eager = None
            try:
                for i in (0, 1):
                    blocks.append(Block(model, i, x, tables[i], mods, rope))
                def run(graph):
                    blocks[0].h.copy_(x)
                    blocks[0].run(graph=graph)
                    blocks[1].h.copy_(blocks[0].h)
                    blocks[1].run(graph=graph)
                run(False)
                status = [b.finish() for b in blocks]
                eager = blocks[1].h.clone()
                if not all(s["ok"] for s in status) or not finite_scan(eager)["finite"]:
                    raise RuntimeError(f"consecutive block failure: {status}")
                point = dict(rows=rows, status=status, finite=True, arena_bytes=sum(b.lib.integration_bytes(b.handle) for b in blocks))
                if rows <= 129:
                    from integration import reference
                    r = rotation()
                    expected, _ = reference(blocks[0], x, r)
                    expected, _ = reference(blocks[1], expected, r)
                    point["fp64_final"] = metrics(eager, expected)
                    if point["fp64_final"]["relative_l2"] >= .004:
                        raise RuntimeError("consecutive FP64 numerical gate failed")
                    del expected, r
                run(True); torch.cuda.synchronize()
                point["graph_bit_exact"] = bool(torch.equal(eager.view(torch.int32), blocks[1].h.view(torch.int32)))
                point["eager"] = measure(lambda: run(False), 1, 3)
                point["graph"] = measure(lambda: run(True), 1, 3)
                point["replay_status"] = [b.finish() for b in blocks]
                if not point["graph_bit_exact"] or not all(s["ok"] for s in point["replay_status"]):
                    raise RuntimeError("consecutive graph mismatch")
                result["results"].append(point)
                save(args.output, result)
            finally:
                torch.cuda.synchronize()
                for b in blocks:
                    b.close()
                del blocks, x, tables, mods, rope, eager
                torch.cuda.empty_cache()
    result["completed"] = True
    save(args.output, result)


if __name__ == "__main__":
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        main()
