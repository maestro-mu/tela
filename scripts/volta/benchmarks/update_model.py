#!/usr/bin/env python3
"""Rebuild Phase 2A inputs from the preserved Phase 1.5 input and measured manifests."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import performance_model as pm


def quantity(value, source, kind="measured"):
    return dict(value=value, kind=kind, source=source)


def check_baseline(baseline):
    graph = baseline["graph"]
    sample, latent = graph["7"]["inputs"], graph["5"]["inputs"]
    forwards = [e for e in baseline["forwards"] if e["event"] == "forward_end"]
    video = [q for n in baseline["nodes"] if n["name"] in {"VAEDecode", "VAEDecodeTiled"} for q in n["quality"]]
    audio = [q for n in baseline["nodes"] if n["name"] in {"VAEDecodeAudio", "VAEDecodeAudioTiled"} for q in n["quality"]]
    if (graph["1"]["inputs"]["unet_name"] != "10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors"
            or (sample["sampler_name"], sample["scheduler"], sample["steps"], sample["cfg"]) != ("lcm", "simple", 8, 1)
            or len(forwards) != 8 or not all(e["finite"] for e in forwards) or baseline.get("cache_hit_nodes")
            or (latent["width"], latent["height"]) != (640, 1152)
            or baseline["requested_frames"] not in {141, 158} or latent["length"] != baseline["requested_frames"]
            or not video or not audio or any(q["shape"] != [baseline["requested_frames"], 1152, 640, 3] for q in video)
            or not all(q["finite"] and q["rms"] > 0 and q["mean_frame_delta"] > 0 for q in video)
            or not all(q["finite"] and q["rms"] > 0 for q in audio)):
        raise ValueError("model updater requires Eros orthfix INT8 LCM/simple CFG1 eight finite forwards at 640x1152; keep other baselines separate")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attention", type=Path, required=True)
    parser.add_argument("--gemm", type=Path)
    parser.add_argument("--memory", type=Path)
    parser.add_argument("--baseline", nargs="*", type=Path, default=[])
    parser.add_argument("--non-dit-proxy", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("scripts/volta/phase-2a-input.json"))
    parser.add_argument("--snapshot", type=Path, required=True)
    args = parser.parse_args()
    original = Path(__file__).resolve().parents[1] / "example-input.json"
    raw = json.loads(original.read_text())
    raw["source_sha"] = "c8dc9680558a89e22b56c7f571126ab09a4942d1"
    raw["sources"]["attention_2a"] = str(args.attention) + "; full H56 FP16 packed layout forward event median, includes layout losses, excludes norm/RoPE/QKV GEMM"
    raw["backends"] = {key: value for key, value in raw["backends"].items() if key in {"initial", "optimized"}}
    raw["workloads"] = {"daily-141": raw["workloads"]["daily"], "daily-158": copy.deepcopy(raw["workloads"]["daily"]), "high": raw["workloads"]["high"]}
    raw["workloads"]["daily-158"]["frames"]["value"] = 158
    for workload in raw["workloads"].values():
        workload["comfy_total_s"].update(value=None, kind="missing")
    baselines = {}
    for path in args.baseline:
        baseline = json.loads(path.read_text())
        if baseline["status"] != "success":
            continue
        check_baseline(baseline)
        frames = baseline["requested_frames"]
        if frames in baselines:
            raise ValueError("provide one consolidated baseline manifest per frame condition")
        baselines[frames] = baseline
        key = f"practical-{frames}"
        source = f"baseline_{frames}"
        raw["sources"][source] = str(path) + "; Eros LCM/simple; NOT matched standard-H3 Euler or quality-validated tela baseline"
        workload = copy.deepcopy(raw["workloads"][f"daily-{frames}"])
        first = next(e for e in baseline["forwards"] if e["event"] == "forward_start")
        text_rows = first["context_shape"][1]
        workload["refiner_text_rows"] = [quantity(text_rows, source)]
        workload["forwards"][0]["text_rows"] = quantity(text_rows, source)
        workload["identity"].update(model="Eros-Max-v1.0-ref2va-orthfix-INT8", sampler="lcm",
            sigma_schedule="exact nine sigmas in baseline manifest; shifts video12/audio3",
            prompt_sha256=baseline["prompt_sha256"], reference_sha256="none", negative_prompt_sha256="none", seed="702026")
        workload["fixture_id"] = "phase2a-public-toy-boat-" + str(frames)
        workload["comfy_total_s"] = quantity(baseline["server_execution_s"], source)
        raw["workloads"][key] = workload
    attention = json.loads(args.attention.read_text())
    sm70_evidence = any("fmha_cutlass" in kernel and "sm70" in kernel
                        for row in attention["results"] for kernel in row["kernels"] + row["forward_with_layout"]["kernels"])
    gemm = json.loads(args.gemm.read_text()) if args.gemm else None
    if gemm:
        raw["sources"]["gemm_2a"] = str(args.gemm) + "; CUDA12.9 cuBLASLt FP16/FP32 beta0, sequential chunks2048; FP16 random oracle pass required, INT8 exactness is separate"
        if any(row.get("k_chunk", 0) > 0 for row in gemm["results"]):
            raw["sources"]["gemm_2a"] += "; extra FP32 chunk accumulator budget included in other_vram_gib"
            extra = 2048 * max(n for n, _ in pm.matrices(pm.unpack(raw["model"], raw["sources"]))) * 4 / pm.GIB
            for scenario in raw["scenarios"].values():
                scenario["other_vram_gib"] = quantity(scenario["other_vram_gib"]["value"] + extra, "gemm_2a", "estimate")
    for workload in raw["workloads"].values():
        data = pm.unpack(workload, raw["sources"])
        model = pm.unpack(raw["model"], raw["sources"])
        shape = pm.shape(data, data["forwards"][0], model)
        q, k = shape["q"], shape["k"]
        matches = [r for r in attention["results"] if r["length"] == q and q == k and r["passed"]]
        workload["measurements"] = dict(attention=[], gemm=[])
        if matches:
            row = matches[0]
            if row["heads"] != 56 or row["dim"] != 128 or not row["dtype"].startswith("torch.float16") or row["reference_peak_tflops"] != 112:
                raise ValueError("Attention measurement must be FP16 H56 d128 with the declared 112 TFLOP/s reference")
            if not sm70_evidence or not all("aten::_scaled_dot_product_efficient_attention" in kernels
                    for kernels in [row["kernels"], row["forward_with_layout"]["kernels"]]):
                raise ValueError("Attention measurement lacks efficient-attention operator traces and dataset Sm70 CUTLASS GPU evidence")
            error = row["forward_with_layout"].get("error", {})
            if not error.get("finite") or error["max_abs"] > .003 or error["relative_l2"] > .002:
                raise ValueError("packed Attention forward requires a passing oracle before model adoption")
            workload["measurements"]["attention"] = [{key: quantity(value, "attention_2a") for key, value in dict(
                q=q, k=k, heads=56, dim=128, seconds=row["forward_with_layout"]["event_ms"]["median"] / 1000).items()}]
        if gemm:
            workload["measurements"]["gemm"] = [{key: quantity(value, "gemm_2a") for key, value in dict(
                m=r["m"], n=r["n"], k=r["k"], seconds=r["event_ms"]["median"] / 1000).items()}
                for r in gemm["results"] if r["m"] == q and r["passed"]]
    if args.memory:
        memory = json.loads(args.memory.read_text())
        raw["sources"]["memory_2a"] = str(args.memory) + "; measured HBM copy and pinned H2D; conversion estimates use W cast once plus M/2048 times measured input cast, three-pass row/column scale+bias, output BF16 packing. Chunk-tail scaling is estimated; no fused epilogue measurement"
        hbm = statistics.median(r["gbs"] for r in memory["results"] if r["name"] == "hbm_copy")
        casts = statistics.median(r["gbs"] for r in memory["results"] if r["name"] in {"int8_to_fp16", "fp32_to_bf16"} and r["role"] == "weight")
        pcie = statistics.median(r["gbs"] for r in memory["results"] if r["name"] == "h2d" and r["pinned"])
        for scenario in raw["scenarios"].values():
            scenario["hbm_eff"] = quantity(min(hbm / 900, 1), "memory_2a")
            scenario["cast_eff"] = quantity(min(casts / hbm, 1), "memory_2a", "estimate")
            scenario["pcie_gbs"] = quantity(min(pcie, raw["hardware"]["pcie_gbs"]["value"]), "memory_2a")
        def elapsed(name, role, shape):
            return statistics.median(r["event_ms"]["median"] / 1000 for r in memory["results"]
                if r["name"] == name and r["role"] == role and r["shape"] == list(shape))
        model = pm.unpack(raw["model"], raw["sources"])
        for workload in raw["workloads"].values():
            unpacked = pm.unpack(workload, raw["sources"])
            m = pm.shape(unpacked, unpacked["forwards"][0], model)["q"]
            conversions = []
            for n, k in pm.matrices(model):
                seconds = elapsed("int8_to_fp16", "weight", (n, k)) + m / 2048 * (
                    elapsed("int8_to_fp16", "input", (2048, k)) +
                    elapsed("row_column_scale_bias_unfused", "output", (2048, n)) +
                    elapsed("fp32_to_bf16", "output", (2048, n)))
                conversions.append({key: quantity(value, "memory_2a", "estimate")
                                    for key, value in dict(m=m, n=n, k=k, seconds=seconds).items()})
            workload["measurements"]["conversion"] = conversions
    if args.non_dit_proxy:
        if 141 not in baselines:
            raise ValueError("non-DiT proxy requires a successful validated 141-frame manifest")
        baseline = baselines[141]
        nodes = baseline["nodes"]
        text_s = sum(n["seconds"] for n in nodes if n["name"] in {"CLIPLoader", "CLIPTextEncode"})
        video_s = sum(n["seconds"] for n in nodes if n["name"] in {"VAEDecode", "VAEDecodeTiled"})
        audio_s = sum(n["seconds"] for n in nodes if n["name"] in {"VAEDecodeAudio", "VAEDecodeAudioTiled"})
        output_s = sum(n["seconds"] for n in nodes if n["name"] in {"CreateVideo", "SaveVideo"})
        text_rows = next(e for e in baseline["forwards"] if e["event"] == "forward_start")["context_shape"][1]
        raw["sources"]["non_dit_proxy"] = "Comfy daily141 measured stages, multiplied by 1/1.5/3 for optimistic/standard/pessimistic tela hypotheses; text normalized from observed rows to reference512. Not measured tela times. Load/configure is still separate unmeasured budget."
        for name, factor in [("optimistic", 1), ("standard", 1.5), ("pessimistic", 3)]:
            scenario = raw["scenarios"][name]
            for key, value in dict(text_s=text_s * 512 / text_rows, video_vae_s=video_s,
                                   audio_vae_s=audio_s, output_s=output_s).items():
                scenario[key] = quantity(value * factor, "non_dit_proxy", "estimate")
    args.output.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n")
    output = pm.calculate(raw)
    snapshot = dict(input_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
                    phase15_input_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
                    command=" ".join(sys.argv), results=[])
    for row in output["results"]:
        snapshot["results"].append({key: row[key] for key in ["workload", "scenario", "backend", "total_s", "stages", "baseline_2x_required_s", "memory", "comparison"]})
    args.snapshot.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n")
    print(pm.markdown(output), end="")


if __name__ == "__main__":
    main()
