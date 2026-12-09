#!/usr/bin/env python3
"""Submit a new public fixture to our isolated instance; read only our request ID."""

import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request
import uuid

from common import save, telemetry

PROMPT = """subject_definitions: A blue wooden toy boat on clear water in a white basin.
summary: The boat drifts slowly across the basin.
retention_analysis: Keep the same boat and basin throughout the shot.
detailed_description: A fixed camera shows the whole basin in flat overcast daylight with deep focus. Small ripples move around the boat.
overall_soundscape: Gentle water ripples. No speech or singing.
non_diegetic_music: None."""


def graph(width, height, frames, steps, model, sampler, scheduler):
    def node(kind, **inputs):
        return dict(class_type=kind, inputs=inputs)
    return {
        "1": node("UNETLoader", unet_name=model, weight_dtype="default"),
        "2": node("CLIPLoader", clip_name="qwen3vl_32b_minimax_h3_int8_convrot.safetensors", type="minimax", device="default"),
        "3": node("CLIPTextEncode", clip=["2", 0], text=PROMPT),
        "4": node("ConditioningZeroOut", conditioning=["3", 0]),
        "5": node("EmptyMiniMaxH3LatentAV", width=width, height=height, length=frames),
        "6": node("MiniMaxH3SigmaShift", model=["1", 0], shift_video=12., shift_audio=3.),
        "7": node("KSampler", model=["6", 0], positive=["3", 0], negative=["4", 0], latent_image=["5", 0],
                  seed=702026, steps=steps, cfg=1., sampler_name=sampler, scheduler=scheduler, denoise=1.),
        "8": node("VAELoader", vae_name="minimax_h3_video_vae_fp16.safetensors"),
        "9": node("VAEDecode", vae=["8", 0], samples=["7", 0]),
        "10": node("VAELoader", vae_name="minimax_h3_audio_vae_fp32.safetensors"),
        "11": node("VAEDecodeAudio", vae=["10", 0], samples=["7", 0]),
        "12": node("CreateVideo", images=["9", 0], audio=["11", 0], fps=24.),
        "13": node("SaveVideo", video=["12", 0], filename_prefix="phase2a/boat", **{"format": "mp4", "format.codec": "h264"}),
    }


def request(base, path, data=None):
    encoded = json.dumps(data).encode() if data is not None else None
    with urllib.request.urlopen(urllib.request.Request(base + path, encoded, {"Content-Type": "application/json"}), timeout=60) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8289")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=1152)
    parser.add_argument("--frames", type=int, default=141)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--model", default="10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors")
    parser.add_argument("--sampler", default="lcm")
    parser.add_argument("--scheduler", default="simple")
    args = parser.parse_args()
    api_graph = graph(args.width, args.height, args.frames, args.steps, args.model, args.sampler, args.scheduler)
    output = dict(graph=api_graph, prompt_sha256=hashlib.sha256(PROMPT.encode()).hexdigest(),
                  reference_sha256="none", negative_prompt="zeroed positive conditioning; CFG1 skips negative forward",
                  seed=702026, fixture_license="CC0-1.0 (new synthetic text, no input media)",
                  gpu_before=telemetry(), status="submitted", requested_frames=args.frames)
    begin = time.perf_counter()
    response = request(args.url, "/prompt", dict(prompt=api_graph, client_id=str(uuid.uuid4())))
    output["prompt_id"] = response["prompt_id"]
    save(args.output, output)
    while True:
        history = request(args.url, "/history/" + response["prompt_id"])
        if response["prompt_id"] in history:
            output.update(history=history[response["prompt_id"]], wall_s=time.perf_counter() - begin,
                          gpu_after=telemetry(), status="finished")
            save(args.output, output)
            print(json.dumps(dict(wall_s=output["wall_s"], status=output["history"]["status"])), flush=True)
            break
        time.sleep(2)


if __name__ == "__main__":
    main()
