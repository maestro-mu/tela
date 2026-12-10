"""Exercise the real Comfy latent transforms on saved sampler/output tensors, CPU only."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from safetensors.torch import load_file

from identity import COMFY, PHASE3A, digest, require


def check():
    sys.path.insert(0, str(COMFY))
    sys.argv = [sys.argv[0], '--cpu']
    from comfy.model_base import MiniMaxH3
    from comfy.latent_formats import MiniMaxH3AV
    from comfy.nested_tensor import NestedTensor
    root = PHASE3A/'reference/tensors'
    final = load_file(str(root/'final-latent.safetensors'))
    carried = load_file(str(root/'final-carried.safetensors'))
    model = MiniMaxH3.__new__(MiniMaxH3)
    torch.nn.Module.__init__(model)
    model.latent_format = MiniMaxH3AV()
    model.latent_shapes = [list(final[k].shape) for k in ('video', 'audio')]
    model.model_sampling = SimpleNamespace(audio_scale=4.)
    output = model.process_latent_out(NestedTensor([carried['video'], carried['audio']]))
    restored = model.process_latent_in(output)
    results = {}
    for i, kind in enumerate(('video', 'audio')):
        require(torch.equal(output.unbind()[i], final[kind]), f'{kind} KSampler boundary mismatch')
        require(torch.equal(restored.unbind()[i], carried[kind]), f'{kind} roundtrip mismatch')
        results[kind] = dict(output_bit_exact=True, carried_roundtrip_bit_exact=True,
                             latent_format_scale=1., sampler_carry_scale=1. if i == 0 else 4.)
    return dict(results=results, no_dit_instantiated=True, device='cpu',
                final_carried_sha256=digest(root/'final-carried.safetensors'),
                source_hashes={p:digest(COMFY/p) for p in ('comfy/model_base.py', 'comfy/samplers.py')},
                capture_source_sha256=digest(PHASE3A/'executed-sources/capture-reference-v2.py'))


if __name__ == '__main__':
    output = Path(sys.argv[1])
    require(not output.exists(), 'output exists')
    output.write_text(json.dumps(check(), indent=2, allow_nan=False)+'\n')
