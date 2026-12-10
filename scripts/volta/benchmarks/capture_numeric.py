"""Opt-in public-fixture captures for Phase 2C.2; dedicated process only."""

import functools
import hashlib
import json
import os
from pathlib import Path

import torch
import comfy.ldm.minimax.model as h3
import comfy.ops

ROOT = Path(os.environ["VOLTA_NUMERIC_DIR"])
ROOT.mkdir(parents=True, exist_ok=True)
FULL_GEMM = os.environ.get("VOLTA_NUMERIC_FULL_GEMM") == "1"
BLOCKS, STEPS = (0, 24, 49), (0, 3, 7)
STATE = dict(step=-1, block=None, segments=[], selected=False)
STEMS = dict(qkv="attn.qkv_proj", out="attn.out_proj", fc1="mlp.fc1", fc2="mlp.fc2")


def emit(**record):
    with (ROOT / "statistics.jsonl").open("a") as handle:
        handle.write(json.dumps(record, allow_nan=False) + "\n")


def save(name, payload):
    path = ROOT / name
    if path.exists():
        raise RuntimeError(f"numeric capture refuses to overwrite {path}")
    torch.save(payload, path)
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return dict(file=path.name, bytes=path.stat().st_size, sha256=digest)


def sample_rows(rows, peaks, minimum):
    chosen = set(torch.linspace(0, rows - 1, 33).long().tolist())
    for a, b, _ in STATE["segments"]:
        chosen.update((a, (a + b - 1) // 2, b - 1))
    chosen.update(peaks.topk(min(4, rows)).indices.tolist())
    chosen.update((minimum / peaks.clamp_min(1e-30)).topk(min(4, rows), largest=False).indices.tolist())
    return sorted(chosen)


def capture_gemm(name, tensor, activation=None, module=None):
    if not STATE["selected"]:
        return
    rows = tensor.shape[0]
    cols = tensor.shape[1] // (2 if activation == "swiglu" else 1)
    peaks, minimum = torch.empty(rows), torch.empty(rows)
    full = torch.empty(rows, cols, dtype=torch.float32) if FULL_GEMM else None
    preactivation = torch.empty_like(tensor, device="cpu") if FULL_GEMM and activation else None
    finite = True
    for start in range(0, rows, 1024):
        chunk = tensor[start:start + 1024]
        if preactivation is not None:
            preactivation[start:start + len(chunk)].copy_(chunk.cpu())
        if activation == "swiglu":
            gate, up = chunk.chunk(2, dim=-1)
            chunk = torch.nn.functional.silu(gate) * up
        chunk = chunk.float()
        finite &= bool(chunk.isfinite().all())
        peaks[start:start + len(chunk)] = chunk.abs().amax(-1).cpu()
        absolute = chunk.abs()
        minimum[start:start + len(chunk)] = torch.where(absolute > 0, absolute, torch.inf).amin(-1).cpu()
        if full is not None:
            full[start:start + len(chunk)].copy_(chunk.cpu())
    selected = sample_rows(rows, peaks, minimum)
    if full is not None:
        sampled = full[selected].clone()
    else:
        sampled = tensor[selected]
        if activation == "swiglu":
            gate, up = sampled.chunk(2, dim=-1)
            sampled = torch.nn.functional.silu(gate) * up
        sampled = sampled.float().cpu()
    boundary = "eager mathematical SwiGLU from actual FC1 output; fused hidden is not materialized" if activation else "actual linear module input"
    payload = dict(x=sampled, rows=selected, source_rows=rows, source_dtype=str(tensor.dtype),
                   boundary=boundary, segments=STATE["segments"])
    if full is not None:
        payload["full_x"] = full
    source_record = None
    if preactivation is not None:
        source_record = save(f"gemm-step{STATE['step']}-block{STATE['block']}-fc2-preactivation.pt", preactivation)
        payload["preactivation"] = source_record
        del preactivation
    record = save(f"gemm-step{STATE['step']}-block{STATE['block']}-{name}.pt", payload)
    weight = getattr(module, "weight", None)
    params = getattr(weight, "_params", None)
    metadata = dict(quant_format=getattr(module, "quant_format", None),
                    layout=str(getattr(weight, "_layout_cls", None)),
                    convrot=bool(getattr(params, "convrot", False)),
                    convrot_groupsize=int(getattr(params, "convrot_groupsize", 0)))
    emit(step=STATE["step"], block=STATE["block"], boundary="gemm_input", name=name,
         weight_key=f"blocks.{STATE['block']}.{STEMS[name]}", shape=[rows, cols],
         dtype=str(tensor.dtype), finite=finite, peak=float(peaks.max()) if finite else None,
         sampled_rows=selected, full_input=FULL_GEMM, input_boundary=boundary,
         weight_metadata=metadata, preactivation=source_record, **record)


def linear_hook(module, arguments):
    capture_gemm(module._volta_numeric_name, arguments[0], module=module)


original_model = h3.MiniMaxH3Model.forward
original_attention = h3.Attention.forward
original_optimized = h3.optimized_attention
original_input_act = comfy.ops.linear_input_act


@functools.wraps(original_model)
def model_forward(self, *args, **kwargs):
    STATE["step"] += 1
    for index in BLOCKS:
        block = self.blocks[index]
        block.attn._volta_numeric_block = index
        for name, path in STEMS.items():
            owner, member = path.split(".")
            module = getattr(getattr(block, owner), member)
            if not hasattr(module, "_volta_numeric_name"):
                module._volta_numeric_name = name
                module._volta_numeric_block = index
                if name != "fc2":
                    module.register_forward_pre_hook(linear_hook)
    return original_model(self, *args, **kwargs)


@functools.wraps(original_attention)
def attention_forward(self, x, *args, **kwargs):
    index = getattr(self, "_volta_numeric_block", None)
    STATE.update(block=index, selected=index in BLOCKS and STATE["step"] in STEPS)
    options = kwargs.get("transformer_options", args[1] if len(args) > 1 else {})
    layout = options.get("minimax_h3_layout")
    STATE["segments"] = list(layout.segments) if layout is not None else []
    # Selection stays live through the MLP until the next block's attention call.
    return original_attention(self, x, *args, **kwargs)


@functools.wraps(original_input_act)
def input_act(linear, x, activation, *args, **kwargs):
    if STATE["selected"] and getattr(linear, "_volta_numeric_name", None) == "fc2":
        if activation != "swiglu":
            raise RuntimeError("unexpected public H3 FC2 input activation")
        capture_gemm("fc2", x, activation, module=linear)
    return original_input_act(linear, x, activation, *args, **kwargs)


@functools.wraps(original_optimized)
def optimized(q, k, v, *args, **kwargs):
    if STATE["selected"]:
        records = {}
        for name, container in zip(("q", "k", "v"), (q, k, v)):
            tensor = container.peek() if hasattr(container, "peek") else container
            if tensor.shape[0] != 1:
                raise RuntimeError("public numeric fixture must have batch1")
            heads, rows, dim = tensor.shape[1:]
            cpu = torch.empty(rows, heads, dim, dtype=torch.float32)
            finite, peak = True, 0.
            for start in range(0, rows, 1024):
                chunk = tensor[0, :, start:start + 1024].transpose(0, 1).float().cpu()
                cpu[start:start + len(chunk)].copy_(chunk)
                finite &= bool(chunk.isfinite().all())
                peak = max(peak, float(chunk.abs().max()))
            record = save(f"step{STATE['step']}-block{STATE['block']}-{name}.pt", cpu)
            records[name] = dict(shape=list(cpu.shape), source_dtype=str(tensor.dtype),
                                 finite=finite, peak=peak if finite else None, **record)
            del cpu
        emit(step=STATE["step"], block=STATE["block"], boundary="post_norm_rope",
             segments=STATE["segments"], layout="L,H,D; no repeated Norm/RoPE", tensors=records)
    return original_optimized(q, k, v, *args, **kwargs)


h3.MiniMaxH3Model.forward = model_forward
h3.Attention.forward = attention_forward
h3.optimized_attention = optimized
comfy.ops.linear_input_act = input_act
