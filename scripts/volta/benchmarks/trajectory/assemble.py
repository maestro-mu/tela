#!/usr/bin/env python3
"""Pack captured exact public input tensors; no seed-based reconstruction."""
import argparse
import json
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file
from compare import digest


def assemble(root, steps=8, text_root=None):
    def load(name):
        return load_file(str(root / (name + '.safetensors')))
    initial, layout = load('initial'), load('layout')
    times, mods, noise = [], [], []
    for step in range(steps):
        t = load(f'time-{step}')['times']
        if len(t) == 1:
            t = t.repeat(2)
        if len(t) != 2:
            raise ValueError('only unmasked text/audio/video fixture is supported')
        times.append(t)
        mods.append(layout['row_mod'] if step == 0 else load(f'mod-{step}')['row_mod'])
        if step < steps - 1:
            n = load(f'noise-{step}')
            noise.append(torch.cat([n['video'].flatten(), n['audio'].flatten()]))
    values = dict(initial_video=initial['video'], initial_audio=initial['audio'], sigmas=initial['sigmas'],
        positions=layout['positions'], row_mod=torch.stack(mods), times=torch.stack(times),
        text_states=load_file(str((text_root or root) / 'text-input-positive.safetensors'))['states'][0], step_noise=torch.stack(noise))
    save_file(values, str(root / 'inputs.safetensors'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--text-root', type=Path)
    parser.add_argument('--model', type=Path, help='also write identity.json for a completed reference request')
    parser.add_argument('--request', type=Path)
    parser.add_argument('--text-request', type=Path)
    parser.add_argument('--comfy-sha')
    args = parser.parse_args()
    assemble(args.root, text_root=args.text_root)
    if args.model:
        if not args.request or not args.comfy_sha:
            parser.error('--model requires --request and --comfy-sha')
        request = json.loads(args.request.read_text())
        if request['status'].get('status_str') != 'success' or not request['status'].get('completed'):
            raise ValueError('reference request did not complete successfully')
        positive = (args.text_root or args.root) / 'text-input-positive.safetensors'
        identity = dict(checkpoint_sha256=digest(args.model), checkpoint_bytes=args.model.stat().st_size,
            input_sha256=digest(args.root/'inputs.safetensors'), comfy_sha=args.comfy_sha,
            reference_request=request['prompt_id'], reference_forwards=8,
            fixture='existing CC0 toy boat; seed702026;640x1152;141frames;LCM/simple;CFG1;shift12/3;no LoRA',
            tensors={x.name:dict(sha256=digest(x),bytes=x.stat().st_size) for x in args.root.glob('*.safetensors')},
            positive_text=dict(sha256=digest(positive),bytes=positive.stat().st_size,source=str(positive)))
        if args.text_request:
            identity['text_request'] = json.loads(args.text_request.read_text())['prompt_id']
        temporary = args.root/'identity.json.tmp'
        temporary.write_text(json.dumps(identity,indent=2,allow_nan=False)+'\n')
        temporary.replace(args.root/'identity.json')
