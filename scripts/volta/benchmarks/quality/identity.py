"""Verify the approved Phase 3A artifacts without modifying them."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
import subprocess

from safetensors import safe_open
from safetensors.torch import load_file
import torch

PHASE3A = Path('/home/mune/tela-phase3a/build-phase3a')
COMFY = Path('/home/mune/ComfyUI')
COMFY_SHA = '9e7bef501473f86a55fa6a2a6b8eb651e0f1ceac'
MODEL = COMFY / 'models/diffusion_models/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors'
CHECKPOINT_SHA = '267331410282a5dab628632d62db1fbac4e96f4e3f8d488099cf33a58bb8e1d2'
INPUT_SHA = '66a656b6d9bfc394c8929aef4e382464295f9e121eef18ab368d8abf8fe4cbed'
REFERENCE_SHA = '87e90ea2ca42a873d8fec6011971d9c0fe90c249866f2195564104c00137eabe'
NATIVE_HASHES = {
    'video': 'e19ea84dd8509f1bb4eca708760735146a5d5b64645e28c859edc502d2211e91',
    'audio': '6b0f95ef30f637248b25e4b8dcdac6247ba6ce1c5b98d5c26f3b09ccd3dbc784',
}
SHAPES = {'video': [1, 24, 42, 72, 40], 'audio': [1, 32, 2, 235]}


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def record(path):
    return dict(path=str(path), bytes=path.stat().st_size, sha256=digest(path))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def latents(side):
    root = PHASE3A / 'reference/tensors'
    if side == 'reference':
        values = load_file(str(root / 'final-latent.safetensors'))
    elif side == 'tela':
        values = {}
        for kind, expected in NATIVE_HASHES.items():
            path = PHASE3A / f'final-normal/{kind}.safetensors'
            require(digest(path) == expected, f'{kind} hash mismatch')
            values[kind] = load_file(str(path))['latent']
    else:
        raise ValueError('unknown side')
    identity = json.loads((root / 'identity.json').read_text())
    require(digest(root / 'final-latent.safetensors') == identity['tensors']['final-latent.safetensors']['sha256'] == REFERENCE_SHA, 'reference hash mismatch')
    for kind, shape in SHAPES.items():
        value = values[kind]
        require(list(value.shape) == shape and value.dtype == torch.float32, f'{kind} shape/dtype')
        require(bool(value.isfinite().all()), f'{kind} nonfinite')
    return values


def verify():
    root = PHASE3A / 'reference/tensors'
    identity = json.loads((root / 'identity.json').read_text())
    run = json.loads((PHASE3A / 'final-normal/run.json').read_text())
    require(subprocess.check_output(['git', '-C', str(COMFY), 'rev-parse', 'HEAD'], text=True).strip() == COMFY_SHA, 'Comfy SHA mismatch')
    require(identity['reference_forwards'] == 8 and run['status'] == 'complete', 'incomplete run')
    for manifest in (identity, run):
        require(manifest['checkpoint_sha256'] == CHECKPOINT_SHA and manifest['input_sha256'] == INPUT_SHA, 'run identity mismatch')
    require(digest(MODEL) == CHECKPOINT_SHA, 'checkpoint mismatch')
    require(digest(root / 'inputs.safetensors') == INPUT_SHA, 'fixture mismatch')
    checked = {}
    for name, item in identity['tensors'].items():
        require(digest(root / name) == item['sha256'], f'fixture tensor mismatch: {name}')
        checked[name] = item
    refs, native = latents('reference'), latents('tela')
    numeric = {}
    for kind in SHAPES:
        a, b = refs[kind].double().flatten(), native[kind].double().flatten()
        numeric[kind] = dict(shape=SHAPES[kind], relative_l2=float((b-a).norm()/a.norm()), cosine=float(torch.nn.functional.cosine_similarity(a, b, dim=0)))
    vaes = {}
    for kind, precision in [('video', 'fp16'), ('audio', 'fp32')]:
        path = COMFY / f'models/vae/minimax_h3_{kind}_vae_{precision}.safetensors'
        with safe_open(str(path), framework='pt') as handle:
            dtypes = Counter(str(handle.get_slice(k).get_dtype()) for k in handle.keys())
            metadata = handle.metadata()
        vaes[kind] = dict(**record(path), storage_dtypes=dict(dtypes), metadata=metadata)
    sources = ['nodes.py', 'comfy/sd.py', 'comfy/latent_formats.py', 'comfy/nested_tensor.py',
               'comfy/model_management.py', 'comfy/model_base.py', 'comfy/samplers.py',
               'comfy/ldm/minimax/vae.py', 'comfy/ldm/minimax/audio_vae.py',
               'comfy_extras/nodes_audio.py', 'comfy_extras/nodes_video.py',
               'comfy_api/latest/_input_impl/video_types.py']
    subprocess.run(['git', '-C', str(COMFY), 'diff', '--quiet', COMFY_SHA, '--', *sources], check=True)
    return dict(comfy_sha=COMFY_SHA, checkpoint=record(MODEL), input=record(root/'inputs.safetensors'),
                phase3a_identity=record(root/'identity.json'), native_run=record(PHASE3A/'final-normal/run.json'),
                reference=record(root/'final-latent.safetensors'),
                native={k: record(PHASE3A/f'final-normal/{k}.safetensors') for k in SHAPES},
                checked_phase3a_tensors=checked, latent_comparison=numeric, vaes=vaes,
                comfy_sources={p: digest(COMFY/p) for p in sources}, source_matches_fixed_head=True, reference_forwards=8,
                native_result=run['result'], scope='read-only existing approved full eight-step artifacts')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    require(not args.output.exists(), 'output exists')
    args.output.write_text(json.dumps(verify(), indent=2, allow_nan=False)+'\n')
