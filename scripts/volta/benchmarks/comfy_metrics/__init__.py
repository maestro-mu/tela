"""Opt-in instrumentation loaded ONLY by the isolated benchmark ComfyUI instance."""

import functools
import json
import os
from pathlib import Path
import time

import torch
import execution
import comfy.ldm.minimax.model as h3
import comfy.samplers

LOG = Path(os.environ["VOLTA_METRICS_LOG"])


def emit(event, **fields):
    with LOG.open("a") as stream:
        stream.write(json.dumps(dict(event=event, monotonic=time.monotonic(), **fields), allow_nan=False) + "\n")


def tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from tensors(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from tensors(item)
    elif hasattr(value, "result"):
        yield from tensors(value.result)


original_map = execution._async_map_node_over_list


@functools.wraps(original_map)
async def timed_map(prompt_id, unique_id, obj, input_data_all, func, allow_interrupt=False, **kwargs):
    if not allow_interrupt:
        return await original_map(prompt_id, unique_id, obj, input_data_all, func, allow_interrupt=allow_interrupt, **kwargs)
    name = obj.__name__ if isinstance(obj, type) else type(obj).__name__
    torch.cuda.synchronize()
    begin = time.perf_counter()
    emit("node_start", prompt_id=prompt_id, node=unique_id, name=name, function=func)
    result = await original_map(prompt_id, unique_id, obj, input_data_all, func, allow_interrupt=allow_interrupt, **kwargs)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - begin
    quality = []
    if name in {"VAEDecode", "VAEDecodeTiled", "VAEDecodeAudio", "VAEDecodeAudioTiled"}:
        for tensor in tensors(result):
            flat = tensor.float().flatten()
            item = dict(shape=list(tensor.shape), finite=bool(torch.isfinite(flat).all()),
                        min=flat.min().item(), max=flat.max().item(), rms=flat.square().mean().sqrt().item())
            if name in {"VAEDecode", "VAEDecodeTiled"}:
                item["mean_frame_delta"] = (tensor[1:].float() - tensor[:-1].float()).abs().mean().item() if len(tensor) > 1 else 0
            quality.append(item)
    emit("node_end", prompt_id=prompt_id, node=unique_id, name=name, seconds=elapsed,
         quality=quality, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
         peak_reserved_bytes=torch.cuda.max_memory_reserved())
    return result


execution._async_map_node_over_list = timed_map
original_forward = h3.MiniMaxH3Model.forward


@functools.wraps(original_forward)
def timed_forward(self, x, timestep, context, *args, **kwargs):
    torch.cuda.synchronize()
    begin = time.perf_counter()
    emit("forward_start", x_shapes=[list(t.shape) for t in tensors(x)], context_shape=list(context.shape),
         timestep=timestep.flatten()[:2].tolist())
    result = original_forward(self, x, timestep, context, *args, **kwargs)
    torch.cuda.synchronize()
    emit("forward_end", seconds=time.perf_counter() - begin,
         finite=all(bool(torch.isfinite(t).all()) for t in tensors(result)))
    return result


h3.MiniMaxH3Model.forward = timed_forward
original_sampler = comfy.samplers.KSampler.__init__


@functools.wraps(original_sampler)
def record_sampler(self, *args, **kwargs):
    original_sampler(self, *args, **kwargs)
    emit("sampler", sigmas=self.sigmas.tolist(), sampler=self.sampler, scheduler=self.scheduler)


comfy.samplers.KSampler.__init__ = record_sampler
NODE_CLASS_MAPPINGS = {}

if os.environ.get("VOLTA_SCALING_DIR"):
    if os.environ.get("VOLTA_ACTIVATION_DIR") or os.environ.get("VOLTA_NUMERIC_DIR"):
        raise RuntimeError("choose one isolated public capture hook")
    import runpy
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "capture_scaling.py"))

if os.environ.get("VOLTA_ACTIVATION_DIR"):
    import runpy
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "capture_activation.py"))

if os.environ.get("VOLTA_NUMERIC_DIR"):
    if os.environ.get("VOLTA_ACTIVATION_DIR"):
        raise RuntimeError("choose one public-fixture activation hook")
    import runpy
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "capture_numeric.py"))
