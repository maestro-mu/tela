"""Bounded scale statistics for every block of the isolated public trajectory."""
import functools
import json
import os
from pathlib import Path

import torch
import comfy.ldm.minimax.model as h3

ROOT = Path(os.environ["VOLTA_SCALING_DIR"])
ROOT.mkdir(parents=True, exist_ok=True)
STATE = dict(step=-1, block=None)


def summarize(container):
    tensor = container.peek() if hasattr(container, "peek") else container
    if tensor.shape[0] != 1 or tensor.shape[-1] != 128:
        raise ValueError("unexpected public trajectory QKV shape")
    heads, rows = tensor.shape[1:3]
    peak = torch.zeros(heads, device=tensor.device)
    count = torch.zeros(heads, device=tensor.device, dtype=torch.int64)
    minimum = torch.zeros(heads, device=tensor.device, dtype=torch.int32)
    maximum = torch.zeros_like(minimum)
    finite = torch.ones((), device=tensor.device, dtype=torch.bool)
    for chunk in tensor[0].split(1024, dim=1):
        values = chunk.float()
        finite &= torch.isfinite(values).all()
        peaks = values.abs().amax(-1)
        shifts = torch.where((peaks > 32) | ((peaks > 0) & (peaks < 2**-10)), torch.frexp(peaks)[1]-5, 0)
        peak = torch.maximum(peak, peaks.amax(-1))
        count += (shifts != 0).sum(-1)
        minimum = torch.minimum(minimum, shifts.amin(-1))
        maximum = torch.maximum(maximum, shifts.amax(-1))
    v_shift = torch.where((peak > 32) | ((peak > 0) & (peak < 2**-10)), torch.frexp(peak)[1]-5, 0)
    return dict(shape=list(tensor.shape), dtype=str(tensor.dtype), finite=bool(finite),
        full_head_peak=peak.tolist(), scaled_rows=count.tolist(),
        exponent_min_including_zero=minimum.tolist(), exponent_max_including_zero=maximum.tolist(),
        head_common_exponent=v_shift.tolist())


original_model = h3.MiniMaxH3Model.forward
original_attention = h3.Attention.forward
original_optimized = h3.optimized_attention


@functools.wraps(original_model)
def model_forward(self, *args, **kwargs):
    STATE["step"] += 1
    for index, block in enumerate(self.blocks):
        block.attn._volta_scaling_block = index
    return original_model(self, *args, **kwargs)


@functools.wraps(original_attention)
def attention_forward(self, *args, **kwargs):
    STATE["block"] = getattr(self, "_volta_scaling_block", None)
    try:
        return original_attention(self, *args, **kwargs)
    finally:
        STATE["block"] = None


@functools.wraps(original_optimized)
def optimized(q, k, v, *args, **kwargs):
    if STATE["block"] is None:
        return original_optimized(q, k, v, *args, **kwargs)
    record = dict(step=STATE["step"], block=STATE["block"], boundary="post_norm_rope",
                  tensors={name: summarize(value) for name, value in zip(("q", "k", "v"), (q, k, v))})
    path = ROOT / "statistics.jsonl"
    with path.open("a") as handle:
        handle.write(json.dumps(record, allow_nan=False) + "\n")
    return original_optimized(q, k, v, *args, **kwargs)


h3.MiniMaxH3Model.forward = model_forward
h3.Attention.forward = attention_forward
h3.optimized_attention = optimized
