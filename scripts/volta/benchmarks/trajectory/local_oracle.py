#!/usr/bin/env python3
"""Independent FP64 fixed-projection and final-head checks at actual native inputs."""
import argparse
import json
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from compare import metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('fixture', type=Path)
    parser.add_argument('native', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    inputs = load_file(str(args.fixture / 'inputs.safetensors'))
    h = load_file(str(args.native / 'head-inputs.safetensors'))['hidden'].double()
    values = load_file(str(args.native / 'head-values.safetensors'))['values'].double()
    embeddings = load_file(str(args.native / 'embed-values.safetensors'))['hidden'].double()
    text_rows = len(inputs['text_states'])
    audio_rows = 2 * inputs['initial_audio'].shape[-1]
    result = dict(heads=[], embeddings=[])
    with safe_open(str(args.model), framework='pt', device='cpu') as model:
        norm = model.get_tensor('final_layer.norm.weight').bfloat16().double()
        adaln_w = model.get_tensor('final_layer.adaln_proj.linear.weight').bfloat16().double()
        adaln_b = model.get_tensor('final_layer.adaln_proj.linear.bias').bfloat16().double()
        curve = model.get_tensor('adaln_t_table').float()
        for step in range(len(h)):
            t = inputs['times'][step].float() * 1024
            lower = t.floor().long().clamp(max=1023)
            c = torch.lerp(curve[lower], curve[lower + 1], (t - lower).unsqueeze(1))
            modulation = (c.double() @ adaln_w.T + adaln_b).reshape(2, 2, 5376)
            for modality, name in enumerate(('video', 'audio')):
                mod_row = int(inputs['row_mod'][step, text_rows + audio_rows if modality == 0 else text_rows]) // 3
                source = h[step, modality]
                normalized = source / (source.square().mean(-1, keepdim=True) + 1e-5).sqrt() * norm
                mod = normalized * (1 + modulation[mod_row, 1]) + modulation[mod_row, 0]
                weight = model.get_tensor(f'final_layer.{name}_out.weight').bfloat16().double()
                bias = model.get_tensor(f'final_layer.{name}_out.bias').float().double()
                expected = mod @ weight.T + bias
                actual = values[step, modality, :, :len(weight)]
                error = metrics(actual, expected)
                absolute = mod.abs() @ weight.abs().T + bias.abs()
                row = (actual - expected).norm(dim=-1) / expected.norm(dim=-1).clamp_min(1e-300)
                error['original_a16_gate'] = (error['relative_l2'] <= .002 and float(row.max()) <= .004 and
                                             bool(((actual - expected).abs() <= absolute * .002 + expected.abs() * 1e-6 + 1e-40).all()))
                result['heads'].append(dict(step=step, modality=name, **error))
        video = inputs['initial_video'].double()
        b, c, t, height, width = video.shape
        video_rows = video.reshape(b,c,t,height//2,2,width//2,2).permute(0,2,3,5,1,4,6).reshape(-1,96)
        audio_rows = inputs['initial_audio'][0].double().permute(1,2,0).reshape(-1,32)
        for index, (name, source) in enumerate((('video', video_rows), ('audio', audio_rows))):
            selected = torch.linspace(0, len(source)-1, 17).long()
            weight = model.get_tensor(f'{name}_patch_proj.weight').bfloat16().double()
            bias = model.get_tensor(f'{name}_patch_proj.bias').float().double()
            expected = source[selected] @ weight.T + bias
            result['embeddings'].append(dict(modality=name, **metrics(embeddings[index], expected)))
    result['passed'] = all(x['original_a16_gate'] for x in result['heads']) and all(x['finite'] and x['relative_l2'] <= .002 for x in result['embeddings'])
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(passed=result['passed'], max_head_rel=max(x['relative_l2'] for x in result['heads']))))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
