#!/usr/bin/env python3
"""Independent full-text refiner mathematics; separate W8A16 and activation-quantized paths."""
import argparse
import json
from pathlib import Path
import sys
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from compare_gemm import rotation,rotate
from compare import metrics,digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('fixture',type=Path)
    p.add_argument('native',type=Path)
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    torch.set_num_threads(8)
    data=load_file(str(args.fixture/'inputs.safetensors'))
    native=load_file(str(args.native/'refined.safetensors'))['hidden']
    reference=load_file(str(args.fixture/'initial-hidden.safetensors'))['hidden'][:len(data['text_states'])]
    r=rotation('cpu')
    result={}
    with safe_open(str(args.model),framework='pt',device='cpu') as file:
        def norm(x,key):
            w=file.get_tensor(key+'.weight').bfloat16().double()
            return x/(x.square().mean(-1,keepdim=True)+1e-5).sqrt()*w
        for quantized in (False,True):
            def project(x,key):
                weight=file.get_tensor(key+'.weight')
                bias=file.get_tensor(key+'.bias').bfloat16().double() if key+'.bias' in file.keys() else 0
                if weight.dtype!=torch.int8:
                    return x@weight.bfloat16().double().T+bias
                rotated=rotate(x,r)
                scale=file.get_tensor(key+'.weight_scale').double().flatten()
                if quantized:
                    z=rotate(x.float(),r.float())
                    xs=z.abs().amax(-1,keepdim=True).clamp_min(1e-30)/127
                    codes=(z/xs).round().clamp(-127,127).double()
                    y=(codes@weight.double().T)*xs.double()*scale
                    return (y+bias).float().double()
                return rotated@weight.double().T*scale+bias
            h=project(data['text_states'].double(),'condition_proj')
            if quantized:h=h.float().double()
            for i in range(2):
                prefix=f'token_refiner.blocks.{i}.'
                source=norm(h,prefix+'norm1')
                if quantized:source=source.float().double()
                q,k,v=project(source,prefix+'attn.qkv_proj').reshape(len(h),3,56,128).unbind(1)
                q=norm(q,prefix+'attn.q_norm');k=norm(k,prefix+'attn.k_norm')
                scores=torch.einsum('qhd,khd->hqk',q,k)/(128**.5)
                attended=torch.einsum('hqk,khd->qhd',scores.softmax(-1),v).flatten(1)
                if quantized:attended=attended.float().double()
                h=h+project(attended,prefix+'attn.out_proj')
                if quantized:h=h.float().double()
                source=norm(h,prefix+'norm2')
                if quantized:source=source.float().double()
                gate,up=project(source,prefix+'mlp.fc1').chunk(2,-1)
                active=torch.nn.functional.silu(gate)*up
                if quantized:active=active.float().double()
                h=h+project(active,prefix+'mlp.fc2')
                if quantized:h=h.float().double()
            h=norm(h,'token_refiner.final_norm')
            name='activation_int8_math' if quantized else 'weight_only_fp64'
            result[name]=dict(native=metrics(native,h),comfy=metrics(reference,h),
                scope='full text rows, all columns/full K; FP64 mathematics; FP32 activation quantization when selected; not an official golden')
            path=args.output.with_name(args.output.stem+'-'+name+'.safetensors')
            save_file(dict(refined=h),str(path));result[name]['sha256']=digest(path)
            print(name,result[name]['native']['relative_l2'],result[name]['comfy']['relative_l2'],flush=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
