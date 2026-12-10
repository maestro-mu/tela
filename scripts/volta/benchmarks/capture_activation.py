"""Opt-in hooks for a new public fixture in the dedicated ComfyUI process only."""
import functools
import hashlib
import json
import os
from pathlib import Path

import torch
import comfy.ldm.minimax.model as h3

ROOT = Path(os.environ["VOLTA_ACTIVATION_DIR"])
ROOT.mkdir(parents=True, exist_ok=True)
STATE = dict(step=-1, block=None, selected=False)
BLOCKS = (0, 24, 49)
STEPS = (0, 3, 7)


def emit(**record):
    with (ROOT / "statistics.jsonl").open("a") as handle:
        handle.write(json.dumps(record, allow_nan=False) + "\n")


def stats(tensor):
    peak = 0.
    finite = True
    for chunk in tensor.split(1024, dim=-2):
        z = chunk.float()
        finite &= bool(z.isfinite().all())
        peak = max(peak, float(z.abs().max()))
    return dict(shape=list(tensor.shape), dtype=str(tensor.dtype), finite=finite,
                peak=peak if finite else None)


original_model = h3.MiniMaxH3Model.forward
original_attention = h3.Attention.forward
original_optimized = h3.optimized_attention


@functools.wraps(original_model)
def model_forward(self, *args, **kwargs):
    STATE["step"] += 1
    for index, block in enumerate(self.blocks):
        block.attn._volta_capture_block = index
    return original_model(self, *args, **kwargs)


@functools.wraps(original_attention)
def attention_forward(self, x, *args, **kwargs):
    block = getattr(self, "_volta_capture_block", None)
    STATE.update(block=block, selected=block in BLOCKS and STATE["step"] in STEPS)
    if STATE["selected"]:
        emit(step=STATE["step"], block=block, boundary="gemm_input", **stats(x))
    try:
        return original_attention(self, x, *args, **kwargs)
    finally:
        STATE["selected"] = False


@functools.wraps(original_optimized)
def optimized(q, k, v, *args, **kwargs):
    if STATE["selected"]:
        values = [item.peek() if hasattr(item, "peek") else item for item in (q, k, v)]
        query, key, value = values
        record = dict(step=STATE["step"], block=STATE["block"], boundary="post_norm_rope",
                      q=stats(query), k=stats(key), v=stats(value))
        peak = torch.zeros((*value.shape[:-2], 1, 1), device=value.device)
        for chunk in value.split(1024, dim=-2):
            peak = torch.maximum(peak, chunk.float().abs().amax(dim=(-2, -1), keepdim=True))
        exponent = torch.frexp(peak)[1] - 14
        max_error = 0.
        for chunk in value.split(1024, dim=-2):
            z = chunk.float()
            restored = torch.ldexp(torch.ldexp(z, -exponent).half().float(), exponent)
            max_error = max(max_error, float((z - restored).abs().max()))
        record.update(v_half_max_abs=max_error, v_abs_guard_pass=max_error <= .001,
                      v_scale_head_min_exp=int(exponent.min()), v_scale_head_max_exp=int(exponent.max()))
        samples = dict(q=query[0, :1, :17].transpose(0, 1).float().cpu(),
                       k=key[0, :1].transpose(0, 1).float().cpu(),
                       v=value[0, :1].transpose(0, 1).float().cpu())
        path = ROOT / f"step{STATE['step']}-block{STATE['block']}.pt"
        torch.save(samples, path)
        record.update(sample=path.name, sample_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      sample_scope="head0; first17 queries x all keys; FP32 view of external model dtype")
        emit(**record)
    return original_optimized(q, k, v, *args, **kwargs)


h3.MiniMaxH3Model.forward = model_forward
h3.Attention.forward = attention_forward
h3.optimized_attention = optimized
