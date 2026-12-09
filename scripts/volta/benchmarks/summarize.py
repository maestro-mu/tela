#!/usr/bin/env python3
"""Human-readable tables generated from compact public measurement manifests."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("docs/volta/benchmarks"))
    args = parser.parse_args()
    root = args.directory
    lines = ["# Phase 2A測定集計", "", "数値は各リンク先manifestから生成。仕様peak比であり、実測SOL比ではない。tela本体の品質/速度を測った表ではない。", "", "## ComfyUI", "",
             "| Frame | Server s | API wall s | TE load+encode s | KSampler s | Video VAE s | Audio VAE s | Output s |", "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for frames in [141, 158]:
        path = root / f"comfy-daily{frames}-manifest.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        def stage(*names):
            return sum(n["seconds"] for n in data["nodes"] if n["name"] in names)
        values = [frames, data["server_execution_s"], data["wall_s"], stage("CLIPLoader", "CLIPTextEncode"), stage("KSampler"), stage("VAEDecode"), stage("VAEDecodeAudio"), stage("CreateVideo", "SaveVideo")]
        lines.append("| " + " | ".join(str(v) if i == 0 else f"{v:.3f}" for i, v in enumerate(values)) + " |")
    lines += ["", "各条件1回。Eros orthfix INT8、LCM/simple、CFG1、8 forward、text91。TE/VAE loadが各nodeへ分散し、stage和とwallの差には同期・検査・controller処理を含む。", "", "## FP16 Dense Attention", "",
              "| L / H56 d128 | Kernel ms | TFLOP/s | /112 | Packed forward ms | Packed TFLOP/s | Torch kernel peak GiB | Packed peak GiB | Oracle rel L2 |", "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in json.loads((root / "attention-final.json").read_text())["results"]:
        full = r["forward_with_layout"]
        rate = 4 * 56 * r["length"]**2 * 128 / (full["event_ms"]["median"] / 1000) / 1e12
        lines.append(f'| {r["length"]} | {r["event_ms"]["median"]:.3f} | {r["tflops"]:.2f} | {r["peak_fraction"]:.1%} | {full["event_ms"]["median"]:.3f} | {rate:.2f} | {r["peak_allocated_bytes"]/2**30:.2f} | {full["peak_allocated_bytes"]/2**30:.2f} | {full["error"]["relative_l2"]:.3g} |')
    lines += ["", "[Attention manifest](attention-final.json)。全head実行。packed peakは比較用の両layout入力を保持したharness上限。各pathのefficient-attention operatorを確認し、多数shapeでSm70 CUDA kernel名を確認。一部CUPTI kernel event名は欠測。", ""]
    for filename, label in [("gemm.json", "一括K GEMM（整数互換未合格の上限参考）"), ("gemm-split1024.json", "K≤1024部分和 GEMM（FP32合算込み）")]:
        path = root / filename
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        rows = sorted({r["m"] for r in data["results"]})
        lines += ["## " + label, "", "| Matrix N×K / TFLOP/s | " + " | ".join(f"M={m}" for m in rows) + " |", "|---|" + "---:|" * len(rows)]
        for name in ["qkv", "out", "fc1", "fc2"]:
            subset = [r for r in data["results"] if r["matrix"] == name]
            if not subset:
                continue
            n, k = subset[0]["n"], subset[0]["k"]
            rates = {r["m"]: r["tflops"] for r in subset}
            lines.append(f"| {name} {n}×{k} | " + " | ".join(f"{rates[m]:.2f}" for m in rows) + " |")
        lines += ["", f"[{filename}]({filename})。workspace32MiB、Mchunk2048、実tail込みの全M。TFLOP/sは主GEMM演算数を総時間で割った実効値。INT8 oracleはsmall全出力、productionはM128・抽出点。", ""]
    lines += ["## HBM / PCIe", "", "| Operation | Buffer MiB | Pinned | GB/s | Event median ms | Wall median ms |", "|---|---:|---|---:|---:|---:|"]
    memory = json.loads((root / "memory.json").read_text())
    for r in memory["results"]:
        if "shape" in r:
            continue
        size = r.get("buffer_bytes", r.get("buffer_bytes_per_direction")) / 2**20
        lines.append(f'| {r["name"]} | {size:g} | {r.get("pinned", "—")} | {r["gbs"]:.2f} | {r["event_ms"]["median"]:.3f} | {r["wall_ms"]["median"]:.3f} |')
    lines += ["", "[memory manifest](memory.json)。HBM copyはread+write、duplexは両方向合算、他は一方向traffic。変換・scale/biasはproduction N/K、chunk2048で別測定。値域bridgeは未合格。", ""]
    (root / "summary.md").write_text("\n".join(lines).rstrip() + "\n")


if __name__ == "__main__":
    main()
