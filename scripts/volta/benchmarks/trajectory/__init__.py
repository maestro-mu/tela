"""Capture only the explicitly submitted public Phase 3A fixture in an isolated process."""
import functools
import hashlib
import json
import os
from pathlib import Path
import time

import torch
from safetensors.torch import save_file
import comfy.ldm.minimax.model as h3
import comfy.k_diffusion.sampling as sampling
import comfy.utils

ROOT = Path(os.environ['TELA_TRAJECTORY_DIR'])
ROOT.mkdir(parents=True, exist_ok=True)
STATE = dict(step=-1)


def dump(name, **tensors):
    path = ROOT / (name + '.safetensors')
    values = {k: v.detach().contiguous().cpu() for k, v in tensors.items()}
    save_file(values, str(path))
    with path.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    emit('tensor', name=name, sha256=digest, bytes=path.stat().st_size,
         tensors={k: dict(shape=list(v.shape), dtype=str(v.dtype)) for k, v in values.items()})


def emit(event, **fields):
    with (ROOT / 'capture.jsonl').open('a') as f:
        f.write(json.dumps(dict(event=event, **fields), allow_nan=False) + '\n')


def streams(x):
    if hasattr(x, 'tensors'):
        return x.tensors
    if isinstance(x, torch.Tensor):
        return comfy.utils.unpack_latents(x, STATE['shapes'])
    return list(x)


def wrap(cls, name, hook):
    original = getattr(cls, name)
    @functools.wraps(original)
    def invoke(self, *args, **kwargs):
        return hook(original, self, *args, **kwargs)
    setattr(cls, name, invoke)


def refiner(fn, self, states):
    positive = bool(states.abs().max())
    dump('text-input-positive' if positive else 'text-input-negative', states=states)
    result = fn(self, states)
    dump('text-output-positive' if positive else 'text-output-negative', states=result)
    return result


def time_embedding(fn, self, unique_t, device, dtype):
    result = fn(self, unique_t, device, dtype)
    dump(f'time-{STATE["step"]}', times=torch.tensor(unique_t), curve=result)
    return result


def blocks(fn, self, h, t_emb, segments, layout, options):
    step = STATE['step']
    mods = torch.empty(len(h), dtype=torch.int32)
    for a, b, row in segments:
        mods[a:b] = row.cpu() if isinstance(row, torch.Tensor) else row
    if step == 0:
        dump('layout', positions=layout.position_ids, row_mod=mods)
        dump('initial-hidden', hidden=h)
        emit('layout', segments=layout.segments, rows=len(h), text_rows=layout.segments[0][1])
    else:
        dump(f'mod-{step}', row_mod=mods)
    for i, block in enumerate(self.blocks):
        block._phase3a_index = i
    return fn(self, h, t_emb, segments, layout, options)


def block(fn, self, x, *args, **kwargs):
    result = fn(self, x, *args, **kwargs)
    index = getattr(self, '_phase3a_index', -1)
    if index in (0, 24, 49):
        rows = torch.linspace(0, len(result) - 1, 17).long().to(result.device)
        dump(f'block-{STATE["step"]}-{index}', rows=rows, hidden=result[rows])
    return result


def forward(fn, self, x, *args, **kwargs):
    STATE['step'] += 1
    torch.cuda.synchronize()
    begin = time.perf_counter()
    result = fn(self, x, *args, **kwargs)
    torch.cuda.synchronize()
    emit('forward', step=STATE['step'], wall_s=time.perf_counter() - begin)
    return result


wrap(h3.MiniMaxH3Model, 'preprocess_text_embeds', refiner)
wrap(h3.MiniMaxH3Model, '_time_embedding', time_embedding)
wrap(h3.MiniMaxH3Model, '_run_blocks', blocks)
wrap(h3.DiTBlock, 'forward', block)
wrap(h3.MiniMaxH3Model, 'forward', forward)
original_lcm = sampling.sample_lcm


@functools.wraps(original_lcm)
def lcm(model, x, sigmas, extra_args=None, callback=None, disable=None, noise_sampler=None, **kwargs):
    STATE['shapes'] = model.inner_model.inner_model.latent_shapes
    video, audio = streams(x)
    dump('initial', video=video, audio=audio, sigmas=sigmas)
    noise_source = noise_sampler or sampling.default_noise_sampler(x, seed=(extra_args or {}).get('seed'))
    count = 0
    def noise(sigma, sigma_next):
        nonlocal count
        result = noise_source(sigma, sigma_next)
        v, a = streams(result)
        dump(f'noise-{count}', video=v, audio=a)
        count += 1
        return result
    def trace(item):
        v, a = streams(item['x'])
        pv, pa = streams(item['denoised'])
        dump(f'step-{item["i"]}', video=v, audio=a, prediction_video=pv, prediction_audio=pa)
        if callback:
            callback(item)
    result = original_lcm(model, x, sigmas, extra_args, trace, disable, noise, **kwargs)
    v, a = streams(result)
    dump('final-carried', video=v, audio=a)
    return result


sampling.sample_lcm = lcm


class SavePhase3ALatent:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'samples': ('LATENT',)}}
    RETURN_TYPES = ()
    FUNCTION = 'save'
    OUTPUT_NODE = True
    CATEGORY = 'testing'
    def save(self, samples):
        v, a = streams(samples['samples'])
        dump('final-latent', video=v, audio=a)
        emit('complete', forwards=STATE['step'] + 1)
        return {}


class SavePhase3AText:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'conditioning': ('CONDITIONING',)}}
    RETURN_TYPES = ()
    FUNCTION = 'save'
    OUTPUT_NODE = True
    CATEGORY = 'testing'
    def save(self, conditioning):
        dump('text-input-positive', states=conditioning[0][0])
        return {}


NODE_CLASS_MAPPINGS = {'SavePhase3ALatent': SavePhase3ALatent, 'SavePhase3AText': SavePhase3AText}


class CheckPhase3ARefiner:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'model': ('MODEL',)}}
    RETURN_TYPES = ()
    FUNCTION = 'check'
    OUTPUT_NODE = True
    CATEGORY = 'testing'
    def check(self, model):
        import comfy.model_management as management
        from safetensors.torch import load_file
        source=Path(os.environ['TELA_TRAJECTORY_SOURCE'])
        states=load_file(str(source/'inputs.safetensors'))['text_states'].unsqueeze(0)
        management.load_models_gpu([model])
        network=model.model.diffusion_model
        result=network.preprocess_text_embeds(states.to(device=management.get_torch_device(),dtype=model.model.get_dtype_inference()))
        expected=load_file(str(source/'initial-hidden.safetensors'))['hidden'][:states.shape[1]].unsqueeze(0)
        actual=result.detach().cpu()
        dump('refiner-recheck',states=actual)
        emit('refiner_recheck',bit_exact=torch.equal(actual,expected),max_abs=float((actual-expected).abs().max()),
             relative_l2=float((actual.double()-expected.double()).norm()/expected.double().norm()))
        return {}


NODE_CLASS_MAPPINGS['CheckPhase3ARefiner']=CheckPhase3ARefiner
