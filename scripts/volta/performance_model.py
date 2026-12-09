#!/usr/bin/env python3
"""Analytic single-GPU performance budgets; no inference or hardware access."""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import sys

GB = 10**9
GIB = 2**30
KINDS = {"measured", "specification", "source", "estimate", "third_party", "missing"}
MODES = {"materialized", "fused", "weight_only", "dp4a", "fp32"}
MODEL_COUNTS = "blocks hidden heads head_dim ffn text_dim refiner_blocks fps audio_hz audio_streams pixel_stride latent_stride latent_channels frame_period frame_base latent_period latent_base rope_freqs".split()
MODEL = ["name", *MODEL_COUNTS, *"dit_weights_gib checkpoint_gib aux_bytes_per_row aux_ops_per_row projection_fraction".split()]
HARDWARE = "name tensor_tflops fp32_tflops hbm_gbs pcie_gbs vram_gib context_gib safety_gib host_gib".split()
SCENARIO = "gemm_eff attention_eff hbm_eff cast_eff fp32_eff dp4a_tops pcie_gbs nvme_gbs resident_fraction overlap query_tile chunk_rows other_vram_gib attention_workspace_gib text_peak_gib vae_peak_gib host_peak_gib load_fixed_s text_s input_s video_vae_s audio_vae_s output_s launch_us launches_per_block".split()
WORKLOAD = "width height frames input_encode_scale refiner_text_rows forwards identity fixture_id comfy_total_s comfy_scope".split()
BACKEND = "mode gemm_scale attention_scale weight_decode_bytes weight_decode_ops".split()
IDENTITY = "model sampler sigma_schedule cfg lora quant attention cache offload audio quality".split()
IDENTITY_HASHES = "prompt_sha256 reference_sha256 negative_prompt_sha256".split()


class MemoryPlanError(ValueError):
    pass


def keys(obj, required, optional=()):
    if not isinstance(obj, dict) or set(obj) - set(required) - set(optional) or set(required) - set(obj):
        raise ValueError(f"expected keys {required}, optional {optional}")


def number(value, *, minimum=0, maximum=math.inf, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"expected finite number, got {value!r}")
    if not minimum <= value <= maximum or (integer and (int(value) != value or value > 2**31 - 1)):
        raise ValueError(f"number outside bounds: {value!r}")
    return value


def unpack(node, sources):
    if isinstance(node, dict) and "value" in node:
        keys(node, ("value", "kind", "source"))
        if node["kind"] not in KINDS or node["source"] not in sources:
            raise ValueError("unknown provenance kind/source")
        value = node["value"]
        if value is None:
            if node["kind"] != "missing":
                raise ValueError("null quantity must be marked missing")
        else:
            number(value)
            if node["kind"] == "missing":
                raise ValueError("missing quantity must be null")
        return value
    if isinstance(node, dict):
        return {k: unpack(v, sources) for k, v in node.items()}
    if isinstance(node, list):
        return [unpack(v, sources) for v in node]
    if isinstance(node, (str, type(None))):
        return node
    raise ValueError("numeric inputs must carry value/kind/source provenance")


def validate(raw):
    keys(raw, ("schema_version", "source_sha", "sources", "model", "hardware", "reference_pixel_frames", "reference_frames", "reference_text_rows", "scenarios", "backends", "workloads"))
    if type(raw["schema_version"]) is not int or raw["schema_version"] != 1:
        raise ValueError("unsupported schema_version")
    if not isinstance(raw["source_sha"], str) or len(raw["source_sha"]) != 40 or any(c not in "0123456789abcdef" for c in raw["source_sha"]):
        raise ValueError("source_sha must be a full commit SHA")
    if not isinstance(raw["sources"], dict) or not raw["sources"] or not all(isinstance(v, str) and v for v in raw["sources"].values()):
        raise ValueError("sources must be nonempty descriptions/URLs")
    data = unpack({k: v for k, v in raw.items() if k != "schema_version"}, raw["sources"])
    keys(data["model"], MODEL)
    keys(data["hardware"], HARDWARE)
    for section in (data["model"], data["hardware"]):
        if not isinstance(section["name"], str) or not section["name"]:
            raise ValueError("name must be a nonempty string")
        for k, value in section.items():
            if k != "name":
                number(value)
    model = data["model"]
    for k in MODEL_COUNTS:
        number(model[k], minimum=1, integer=True)
    if model["pixel_stride"] % model["latent_stride"]:
        raise ValueError("pixel_stride must be a multiple of latent_stride")
    for k in ("tensor_tflops", "fp32_tflops", "hbm_gbs", "pcie_gbs", "vram_gib", "host_gib"):
        number(data["hardware"][k], minimum=1e-12)
    for k in ("reference_pixel_frames", "reference_frames", "reference_text_rows"):
        number(data[k], minimum=1e-12)
    for collection in ("scenarios", "backends", "workloads"):
        if not isinstance(data[collection], dict) or not data[collection]:
            raise ValueError(f"{collection} must be nonempty")
    for scenario in data["scenarios"].values():
        keys(scenario, SCENARIO)
        for value in scenario.values():
            number(value)
        for k in ("gemm_eff", "attention_eff", "hbm_eff", "cast_eff", "fp32_eff"):
            number(scenario[k], minimum=1e-12, maximum=1)
        for k in ("resident_fraction", "overlap"):
            number(scenario[k], maximum=1)
        for k in ("dp4a_tops", "pcie_gbs", "nvme_gbs"):
            number(scenario[k], minimum=1e-12)
        number(scenario["pcie_gbs"], maximum=data["hardware"]["pcie_gbs"])
        for k in ("query_tile", "chunk_rows"):
            number(scenario[k], minimum=1, integer=True)
    for backend in data["backends"].values():
        keys(backend, BACKEND)
        if backend["mode"] not in MODES:
            raise ValueError("unknown backend mode")
        for k in BACKEND[1:]:
            number(backend[k], minimum=1e-12 if k.endswith("scale") else 0)
    for workload in data["workloads"].values():
        keys(workload, WORKLOAD, ("measurements",))
        measurements = workload.get("measurements", {})
        keys(measurements, (), ("attention", "gemm", "conversion", "projection"))
        for kind, dimensions in {"attention": ("q", "k", "heads", "dim"), "gemm": ("m", "n", "k"),
                                 "conversion": ("m", "n", "k"), "projection": ("m", "n", "k")}.items():
            seen = set()
            rows = measurements.get(kind, [])
            if not isinstance(rows, list):
                raise ValueError("measurements must be lists")
            for row in rows:
                keys(row, (*dimensions, "seconds"))
                for key in dimensions:
                    number(row[key], minimum=1, integer=True)
                number(row["seconds"], minimum=1e-12)
                key = tuple(row[d] for d in dimensions)
                if key in seen:
                    raise ValueError("duplicate measurement shape")
                seen.add(key)
        for k in ("width", "height", "frames"):
            number(workload[k], minimum=1, integer=True)
        if workload["width"] % model["pixel_stride"] or workload["height"] % model["pixel_stride"]:
            raise ValueError("output dimensions must respect pixel_stride")
        latent_frames(workload["frames"], model)
        number(workload["input_encode_scale"])
        keys(workload["identity"], IDENTITY, (*IDENTITY_HASHES, "seed"))
        if not all(isinstance(v, str) and v for v in workload["identity"].values()):
            raise ValueError("identity must contain nonempty descriptive strings")
        if workload["identity"]["quality"] not in {"validated", "unverified"}:
            raise ValueError("quality must be validated or unverified")
        for key in IDENTITY_HASHES:
            digest = workload["identity"].get(key)
            if digest is not None and not (len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)) and not (key != "prompt_sha256" and digest == "none"):
                raise ValueError("comparison hashes must be SHA256 (or none for absent ref/negative)")
        if "seed" in workload["identity"]:
            seed = workload["identity"]["seed"]
            if not seed.isdecimal() or not 0 <= int(seed) < 2**64:
                raise ValueError("matched fixture seed must be a fixed unsigned 64-bit integer string")
        for k in ("fixture_id", "comfy_scope"):
            if workload[k] is not None and (not isinstance(workload[k], str) or not workload[k]):
                raise ValueError(f"{k} must be a nonempty string or null")
        if workload["comfy_total_s"] is not None:
            number(workload["comfy_total_s"], minimum=1e-12)
        if not isinstance(workload["refiner_text_rows"], list) or not workload["refiner_text_rows"]:
            raise ValueError("refiner_text_rows must list each conditioning pass once")
        for rows in workload["refiner_text_rows"]:
            number(rows, minimum=1, integer=True)
        if not isinstance(workload["forwards"], list) or not workload["forwards"]:
            raise ValueError("forward schedule must be nonempty")
        prefilled = set()
        for forward in workload["forwards"]:
            keys(forward, ("branch", "count", "text_rows", "reference_rows"), ("active_rows",))
            if forward["branch"] not in {"conditional", "unconditional", "extra"}:
                raise ValueError("unknown forward branch")
            for k in ("count", "text_rows", "reference_rows"):
                number(forward[k], minimum=0 if k == "reference_rows" else 1, integer=True)
            dimensions = shape(workload, forward, model)
            cache_key = (forward["branch"], forward["text_rows"], forward["reference_rows"], dimensions["k"])
            if dimensions["q"] == dimensions["k"]:
                prefilled.add(cache_key)
            elif cache_key not in prefilled:
                raise ValueError("active_rows requires an earlier full-row prefill of the same branch/shape")
    return data


def latent_frames(frames, model):
    if frames == 1:
        return 1
    if frames < model["frame_base"] or (frames - model["frame_base"]) % model["frame_period"]:
        raise ValueError("video frames must be frame_base + n*frame_period")
    return (frames - model["frame_base"]) // model["frame_period"] * model["latent_period"] + model["latent_base"]


def shape(workload, forward, model):
    video = latent_frames(workload["frames"], model) * (workload["height"] // model["pixel_stride"]) * (workload["width"] // model["pixel_stride"])
    audio = model["audio_streams"] * round(workload["frames"] / model["fps"] * model["audio_hz"]) if workload["frames"] > 1 else 0
    keys_rows = video + audio + forward["text_rows"] + forward["reference_rows"]
    query_rows = forward.get("active_rows", keys_rows)
    number(query_rows, minimum=1, maximum=keys_rows, integer=True)
    number(keys_rows, minimum=1, integer=True)
    return {"video": video, "audio": audio, "text": forward["text_rows"], "reference": forward["reference_rows"], "q": query_rows, "k": keys_rows}


def matrices(model):
    h, a, f = model["hidden"], model["heads"] * model["head_dim"], model["ffn"]
    return [(3 * a, h), (h, a), (2 * f, h), (h, f)]


def gemm_flops(m, n, k):
    return 2 * m * n * k


def attention_flops(q, k, heads, dim):
    return 4 * q * k * heads * dim


def roofline(flops, byte_count, tflops, gbs):
    return max(flops / (tflops * 10**12), byte_count / (gbs * GB))


def uncovered_transfer(compute_s, transfer_s, overlap):
    return transfer_s - overlap * min(compute_s, transfer_s)


def matrix_time(rows, n, k, hardware, scenario, backend):
    mode = backend["mode"]
    chunks = math.ceil(rows / scenario["chunk_rows"])
    weight, inputs, outputs = n * k, rows * k, rows * n
    bw = hardware["hbm_gbs"] * scenario["hbm_eff"]
    cast_bw = bw * scenario["cast_eff"]
    rate = hardware["tensor_tflops"] * min(1, scenario["gemm_eff"] * backend["gemm_scale"])
    convert = 0
    if mode in {"materialized", "weight_only"}:
        traffic = 2 * weight * chunks + 2 * inputs + 4 * outputs
        input_cast = 4 if mode == "weight_only" else 3
        convert = (3 * weight + input_cast * inputs + 6 * outputs) / (cast_bw * GB)
    elif mode == "fused":
        traffic = weight * chunks + inputs + 2 * outputs
    elif mode == "dp4a":
        traffic = weight * chunks + inputs + 4 * outputs
        convert = 6 * outputs / (cast_bw * GB)
        rate = scenario["dp4a_tops"]
    else:
        traffic = 4 * weight * chunks + 4 * inputs + 4 * outputs
        rate = hardware["fp32_tflops"] * scenario["fp32_eff"]
        convert = (5 * weight + 5 * inputs + 6 * outputs) / (cast_bw * GB)
    if mode == "weight_only":
        convert += backend["weight_decode_bytes"] * weight / (cast_bw * GB)
        convert += backend["weight_decode_ops"] * weight / (hardware["fp32_tflops"] * scenario["fp32_eff"] * 10**12)
    return roofline(gemm_flops(rows, n, k), traffic, rate, bw), convert


def memory(workload, shapes, model, hardware, scenario, backend):
    main = model["blocks"] * sum(n * k for n, k in matrices(model))
    extra = model["dit_weights_gib"] * GIB - main
    if extra < 0:
        raise ValueError("dit_weights_gib is smaller than the main INT8 matrices")
    a, h = model["heads"] * model["head_dim"], model["hidden"]
    rows, video = max(s["k"] for s in shapes), max(s["video"] for s in shapes)
    latent_row_bytes = (model["pixel_stride"] // model["latent_stride"])**2 * model["latent_channels"] * 4
    rope_row_bytes = 3 * model["rope_freqs"] * 4 * 2
    activation = rows * (4 * h + 8 * a + rope_row_bytes) + 5 * latent_row_bytes * video
    chunk = min(scenario["chunk_rows"], max(s["q"] for s in shapes))
    temp = 0
    if backend["mode"] in {"materialized", "weight_only", "fp32"}:
        factor = 4 if backend["mode"] == "fp32" else 2
        temp = factor * (2 * model["ffn"] * h + h * model["ffn"] + chunk * model["ffn"]) + 4 * chunk * 2 * model["ffn"]
        if backend["mode"] == "weight_only":
            temp += 4 * max(n * k for n, k in matrices(model))
    resident = scenario["resident_fraction"]
    ring = 2 * max(n * k + 4 * n for n, k in matrices(model)) if resident < 1 else 0
    scratch = max(temp, scenario["attention_workspace_gib"] * GIB)
    reserve = (hardware["context_gib"] + hardware["safety_gib"] + scenario["other_vram_gib"]) * GIB
    dit = extra + resident * main + activation + scratch + ring + reserve
    peak = max(dit / GIB, scenario["text_peak_gib"], scenario["vae_peak_gib"])
    if peak > hardware["vram_gib"] or scenario["host_peak_gib"] > hardware["host_gib"]:
        raise MemoryPlanError("estimated memory plan exceeds hardware capacity; revise residency/tiling explicitly")
    return {"main_weights_gib": main / GIB, "other_weights_gib": extra / GIB, "resident_main_gib": resident * main / GIB,
            "activation_gib": activation / GIB, "scratch_gib": scratch / GIB, "ring_gib": ring / GIB,
            "reserve_gib": reserve / GIB, "dit_peak_gib": dit / GIB, "peak_gib": peak, "host_peak_gib": scenario["host_peak_gib"]}


def estimate(workload, model, hardware, scenario, backend, reference_pixel_frames, reference_frames, reference_text_rows):
    shapes = [shape(workload, f, model) for f in workload["forwards"]]
    mem = memory(workload, shapes, model, hardware, scenario, backend)
    gemm = attention = convert = auxiliary = launches = gemm_ops = attention_ops = 0
    a = model["heads"] * model["head_dim"]
    bw = hardware["hbm_gbs"] * scenario["hbm_eff"]
    scalar_rate = hardware["fp32_tflops"] * scenario["fp32_eff"]
    measured = workload.get("measurements", {})
    for forward, dimensions in zip(workload["forwards"], shapes):
        count = forward["count"] * model["blocks"]
        q, k = dimensions["q"], dimensions["k"]
        for n, inner in matrices(model):
            time, cast = matrix_time(q, n, inner, hardware, scenario, backend)
            if backend["mode"] in {"materialized", "fused", "weight_only"}:
                for point in measured.get("gemm", []):
                    if (point["m"], point["n"], point["k"]) == (q, n, inner):
                        time = point["seconds"] / backend["gemm_scale"]
            if backend["mode"] == "materialized":
                for point in measured.get("conversion", []):
                    if (point["m"], point["n"], point["k"]) == (q, n, inner):
                        cast = point["seconds"]
            gemm_time = count * time * (1 + model["projection_fraction"])
            for point in measured.get("projection", []):
                if (point["m"], point["n"], point["k"]) == (q, n, inner):
                    gemm_time = count * (time + point["seconds"])
            gemm += gemm_time
            convert += count * cast
            gemm_ops += count * gemm_flops(q, n, inner)
        ops = attention_flops(q, k, model["heads"], model["head_dim"])
        kv_reads = math.ceil(q / scenario["query_tile"])
        traffic = 4 * a * q + 4 * a * k * kv_reads
        rate = hardware["tensor_tflops"] * min(1, scenario["attention_eff"] * backend["attention_scale"])
        attention_time = roofline(ops, traffic, rate, bw)
        for point in measured.get("attention", []):
            if (point["q"], point["k"], point["heads"], point["dim"]) == (q, k, model["heads"], model["head_dim"]):
                attention_time = point["seconds"] / backend["attention_scale"]
        attention += count * attention_time
        attention_ops += count * ops
        auxiliary += count * roofline(q * model["aux_ops_per_row"], q * model["aux_bytes_per_row"], scalar_rate, bw * scenario["cast_eff"])
        launches += count * scenario["launches_per_block"] * scenario["launch_us"] / 10**6
    refiner = 0
    weights = sum(n * k for n, k in matrices(model))
    for rows in workload["refiner_text_rows"]:
        ops = 2 * rows * (model["text_dim"] * model["hidden"] + model["refiner_blocks"] * weights)
        ops += model["refiner_blocks"] * attention_flops(rows, rows, model["heads"], model["head_dim"])
        traffic = 2 * (model["text_dim"] * model["hidden"] + model["refiner_blocks"] * weights)
        refiner += roofline(ops, traffic, hardware["tensor_tflops"] * scenario["gemm_eff"], bw)
        refiner += 2 * traffic / (bw * scenario["cast_eff"] * GB)
    forward_count = sum(f["count"] for f in workload["forwards"])
    streamed = (1 - scenario["resident_fraction"]) * mem["main_weights_gib"] * GIB * forward_count
    transfer = streamed / (scenario["pcie_gbs"] * GB)
    compute = gemm + attention + convert + auxiliary + launches
    uncovered = uncovered_transfer(compute, transfer, scenario["overlap"])
    volume = workload["width"] * workload["height"] * workload["frames"] / reference_pixel_frames
    text_scale = sum(workload["refiner_text_rows"]) / reference_text_rows
    initial_upload = (mem["other_weights_gib"] + mem["resident_main_gib"]) * GIB
    stages = {"load_configure_s": scenario["load_fixed_s"] + initial_upload / (scenario["pcie_gbs"] * GB),
              "text_encode_s": scenario["text_s"] * text_scale, "input_encode_s": scenario["input_s"] * workload["input_encode_scale"],
              "refiner_s": refiner, "gemm_s": gemm, "attention_s": attention, "conversion_s": convert,
              "other_s": auxiliary + launches, "uncovered_transfer_s": uncovered,
              "video_vae_s": scenario["video_vae_s"] * volume,
              "audio_vae_s": scenario["audio_vae_s"] * workload["frames"] / reference_frames,
              "output_s": scenario["output_s"] * volume}
    total = sum(stages.values())
    cold_extra = model["checkpoint_gib"] * GIB / (scenario["nvme_gbs"] * GB)
    return {"shapes": shapes, "forward_count": forward_count, "stages": stages, "dit_s": compute + uncovered,
            "total_s": total, "cold_total_s": total + cold_extra, "cold_extra_load_s": cold_extra,
            "main_gemm_pflops": gemm_ops / 10**15, "attention_pflops": attention_ops / 10**15,
            "main_compute_lower_s": (gemm_ops + attention_ops) / (hardware["tensor_tflops"] * 10**12),
            "streamed_gb": streamed / GB, "transfer_s": transfer, "dit_overlap_bounds_s": [max(compute, transfer), compute + transfer],
            "baseline_2x_required_s": 2 * total, "memory": mem}


def signature(workload, model, hardware):
    identity = {k: v for k, v in workload.items() if k not in {"comfy_total_s", "comfy_scope", "measurements"}}
    identity.update(model={k: model[k] for k in ["name", *MODEL_COUNTS]}, hardware=hardware["name"])
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def calculate(raw):
    data = validate(raw)
    results = []
    for name, workload in data["workloads"].items():
        scope = signature(workload, data["model"], data["hardware"])
        provenance = raw["workloads"][name]["comfy_total_s"]["kind"]
        for scenario_name, scenario in data["scenarios"].items():
            for backend_name, backend in data["backends"].items():
                result = estimate(workload, data["model"], data["hardware"], scenario, backend, data["reference_pixel_frames"], data["reference_frames"], data["reference_text_rows"])
                base = workload["comfy_total_s"]
                conditional = base is not None and provenance == "estimate"
                complete = all(k in workload["identity"] for k in [*IDENTITY_HASHES, "seed"])
                matched = base is not None and provenance == "measured" and complete and workload["identity"]["quality"] == "validated" and workload["fixture_id"] and workload["comfy_scope"] == scope
                if backend["mode"] == "weight_only":
                    conditional = matched = False
                result.update(workload=name, scenario=scenario_name, backend=backend_name, signature=scope,
                              comparison="conditional_budget" if conditional else "matched_baseline_over_estimate" if matched else "unavailable",
                              speedup_estimate=base / result["total_s"] if matched else None,
                              conditional_ratio=base / result["total_s"] if conditional else None)
                json.dumps(result, allow_nan=False)
                results.append(result)
    return {"schema_version": 1, "source_sha": raw["source_sha"], "inputs": raw, "results": results}


def sensitivity(raw):
    data = validate(raw)
    output = []
    scenario_name = "standard" if "standard" in data["scenarios"] else next(iter(data["scenarios"]))
    backend_name = next(iter(data["backends"]))
    tests = {"gemm_eff": [0.25, 0.5, 0.75], "attention_eff": [0.1, 0.25, 0.5], "cast_eff": [0.3, 0.6, 1.0],
             "resident_fraction": [0.5, 0.75, 1.0], "pcie_gbs": [8, 11, 14], "forward_multiplier": [0.5, 1, 2], "non_dit_multiplier": [0.5, 1, 2]}
    for name, workload in data["workloads"].items():
        for parameter, values in tests.items():
            for value in values:
                w, s = copy.deepcopy(workload), data["scenarios"][scenario_name].copy()
                point = {"workload": name, "scenario": scenario_name, "backend": backend_name, "parameter": parameter, "value": value, "kind": "estimate"}
                if parameter == "forward_multiplier":
                    if any(f["count"] * value != int(f["count"] * value) or f["count"] * value < 1 for f in w["forwards"]):
                        output.append({**point, "total_s": None, "status": "inapplicable_noninteger_forwards"})
                        continue
                    for f in w["forwards"]:
                        f["count"] = number(f["count"] * value, minimum=1, integer=True)
                elif parameter == "non_dit_multiplier":
                    pass
                else:
                    s[parameter] = value
                if parameter in {"attention_eff", "gemm_eff"}:
                    w.get("measurements", {}).pop(parameter.removesuffix("_eff"), None)
                if parameter == "cast_eff":
                    for point in w.get("measurements", {}).get("conversion", []):
                        point["seconds"] *= data["scenarios"][scenario_name]["cast_eff"] / value
                if s["pcie_gbs"] > data["hardware"]["pcie_gbs"]:
                    continue
                try:
                    r = estimate(w, data["model"], data["hardware"], s, data["backends"][backend_name], data["reference_pixel_frames"], data["reference_frames"], data["reference_text_rows"])
                except MemoryPlanError as error:
                    output.append({**point, "total_s": None, "status": "infeasible_memory_plan", "reason": str(error)})
                    continue
                total = r["dit_s"] + value * (r["total_s"] - r["dit_s"]) if parameter == "non_dit_multiplier" else r["total_s"]
                output.append({**point, "total_s": total, "peak_gib": r["memory"]["peak_gib"]})
    return output


def markdown(output):
    lines = ["| Workload | Backend | Scenario | Warm s | Cold s | Conditional ratio | Peak GiB |", "|---|---|---|---:|---:|---:|---:|"]
    for r in output["results"]:
        ratio = r["conditional_ratio"]
        lines.append(f'| {r["workload"]} | {r["backend"]} | {r["scenario"]} | {r["total_s"]:.1f} | {r["cold_total_s"]:.1f} | {f"{ratio:.2f}" if ratio is not None else "—"} | {r["memory"]["peak_gib"]:.2f} |')
    if "sensitivity" in output:
        lines += ["", "| Workload | Parameter | Value | Warm s / status |", "|---|---|---:|---|"]
        for point in output["sensitivity"]:
            value = f'{point["total_s"]:.1f}' if point["total_s"] is not None else point["status"]
            lines.append(f'| {point["workload"]} | {point["parameter"]} | {point["value"]} | {value} |')
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("example-input.json"))
    parser.add_argument("--format", choices=("json", "markdown"), default="json")
    parser.add_argument("--sensitivity", action="store_true")
    args = parser.parse_args(argv)
    try:
        raw = json.loads(args.input.read_text(), parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"invalid JSON constant {value}")))
        output = calculate(raw)
        if args.sensitivity:
            output["sensitivity"] = sensitivity(raw)
        print(markdown(output) if args.format == "markdown" else json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False), end="\n")
        return 0
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
