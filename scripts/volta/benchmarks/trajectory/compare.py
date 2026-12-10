#!/usr/bin/env python3
"""Compare each native modality and step to the same-checkpoint captured trajectory."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from safetensors.torch import load_file


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def metrics(actual, expected):
    a, b = actual.double().flatten(), expected.double().flatten()
    if a.shape != b.shape:
        raise ValueError('comparison shape mismatch')
    delta = a - b
    finite = bool(a.isfinite().all() and b.isfinite().all())
    if not finite:
        return dict(finite=False)
    norm = b.norm().clamp_min(1e-300)
    return dict(finite=True, max_abs=float(delta.abs().max()), relative_l2=float(delta.norm() / norm),
        p99_abs=float(delta.abs().quantile(.99)), bias=float(delta.mean()),
        cosine=float(torch.dot(a, b) / (a.norm() * norm).clamp_min(1e-300)),
        native_rms=float(a.square().mean().sqrt()), reference_rms=float(b.square().mean().sqrt()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('native', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int)
    parser.add_argument('--unverified-diagnostic', action='store_true')
    args = parser.parse_args()
    native_manifest = args.native / 'run.json'
    reference_manifest = args.reference / 'identity.json'
    verified = False
    if native_manifest.exists() and reference_manifest.exists():
        native_identity=json.loads(native_manifest.read_text())
        reference_identity=json.loads(reference_manifest.read_text())
        if native_identity['status'] != 'complete':
            raise ValueError('native run did not complete')
        for key in ('checkpoint_sha256','input_sha256'):
            if native_identity[key] != reference_identity[key]:
                raise ValueError('reference/native identity mismatch: '+key)
        if digest(args.reference/'inputs.safetensors') != reference_identity['input_sha256']:
            raise ValueError('reference input hash changed')
        for root, records in ((args.reference,reference_identity['tensors']), (args.native,native_identity['outputs'])):
            for name,item in records.items():
                if digest(root/name) != item['sha256']:
                    raise ValueError('tensor artifact hash changed: '+str(root/name))
        verified=True
    elif not args.unverified_diagnostic:
        raise ValueError('completed native and reference identity manifests are required')
    def ref(name):
        return load_file(str(args.reference / (name + '.safetensors')))
    def native(name):
        return load_file(str(args.native / (name + '.safetensors')))
    initial = ref('initial')
    nv = initial['video'].numel()
    reference_steps = len(initial['sigmas']) - 1
    count = args.steps if args.steps is not None else reference_steps
    if not 1 <= count <= reference_steps:
        raise ValueError('comparison steps out of range')
    report = dict(same_checkpoint=verified, forwards=count, reference_steps=reference_steps, full_trajectory=count == reference_steps, numerical_policy='normal; FP32 state; W8A16 main/refiner; W16 fixed/head; BF16 RoPE',
        reference_precision='Comfy V100 FP32 manual cast with INT8 activation quantization/emulation', steps=[])
    for step in range(count):
        prediction = native(f'prediction-{step}')['packed']
        latent = native(f'latent-{step}')['packed']
        expected = ref(f'step-{step}')
        updated = ref(f'step-{step+1}') if step + 1 < reference_steps else ref('final-carried')
        item = dict(step=step, sigma=float(initial['sigmas'][step]), modalities={})
        sigma_next = initial['sigmas'][step+1]
        noise = ref(f'noise-{step}') if float(sigma_next)>0 else None
        for modality, sl in [('video', slice(None, nv)), ('audio', slice(nv, None))]:
            math_update = prediction[sl].double() if noise is None else (1.-float(sigma_next))*prediction[sl].double()+float(sigma_next)*noise[modality].double().flatten()
            recurrence_error=(1.-float(sigma_next))*(prediction[sl].double()-expected['prediction_'+modality].double().flatten())
            actual_error=latent[sl].double()-updated[modality].double().flatten()
            item['modalities'][modality] = dict(prediction=metrics(prediction[sl], expected['prediction_' + modality]),
                updated_latent=metrics(latent[sl], updated[modality]),sampler_fp64=metrics(latent[sl],math_update),
                error_recurrence_max_abs=float((actual_error-recurrence_error).abs().max()))
        report['steps'].append(item)
    for modality in (('video', 'audio') if count == reference_steps else ()):
        path = args.native / (modality + '.safetensors')
        report['final_' + modality] = dict(metrics=metrics(native(modality)['latent'], ref('final-latent')[modality]),
            sha256=digest(path), shape=list(native(modality)['latent'].shape), dtype='F32', scale=1.)
    text_rows = len(load_file(str(args.reference / 'inputs.safetensors'))['text_states'])
    reference_h = ref('initial-hidden')['hidden'][:text_rows]
    report['refiner'] = metrics(native('refined')['hidden'], reference_h)
    sample_path = args.native / 'block-samples.safetensors'
    if sample_path.exists():
        samples = native('block-samples')['hidden']
        report['block_samples'] = [dict(step=step, block=block,
            metrics=metrics(samples[step, index], ref(f'block-{step}-{block}')['hidden']))
            for step in range(count) for index, block in enumerate((0, 24, 49))]
    scale_path = args.native / 'attention-scales.safetensors'
    if scale_path.exists():
        scales = native('attention-scales')['scales']
        fast = (scales[:, :, 0] == 0) & (scales[:, :, 1] == 0)
        report['dispatch'] = dict(fast_heads=int(fast.sum()), total_heads=fast.numel(),
            all_head_fast_invocations=int(fast.all(-1).sum()), invocations=fast.shape[0] * fast.shape[1],
            by_step=[dict(step=i, fast=int(fast[i].sum()), total=fast[i].numel()) for i in range(count)],
            by_block=[dict(block=i, fast=int(fast[:, i].sum()), total=fast[:, i].numel()) for i in range(50)],
            q_scaled=int((scales[:, :, 0] != 0).sum()), k_scaled=int((scales[:, :, 1] != 0).sum()),
            v_exponent_min=int(scales[:, :, 2].min()), v_exponent_max=int(scales[:, :, 2].max()))
    if scale_path.exists() and scales.shape[2] >= 9:
        report['dispatch']['sampled_q_exponent_range'] = [int(scales[:,:,3:6].min()),int(scales[:,:,3:6].max())]
        report['dispatch']['sampled_k_exponent_range'] = [int(scales[:,:,6:9].min()),int(scales[:,:,6:9].max())]
        report['dispatch']['exponent_sample_rows'] = [0, 'floor((L-1)/2)', 'L-1']
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: report[k] for k in ('refiner', 'final_video', 'final_audio', 'dispatch') if k in report}, indent=2))


if __name__ == '__main__':
    main()
