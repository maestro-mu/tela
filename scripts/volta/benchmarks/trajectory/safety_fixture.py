#!/usr/bin/env python3
"""Derived small-shape API/sanitizer fixture, never a render or performance/quality workload."""
import argparse
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('destination',type=Path)
    args=p.parse_args()
    x=load_file(str(args.source/'inputs.safetensors'))
    text=len(x['text_states'])
    video=x['initial_video'][:,:,:1,:2,:2].contiguous()
    audio=x['initial_audio'][:,:,:,:5].contiguous()
    old_audio_t=x['initial_audio'].shape[-1]
    indices=torch.cat([torch.arange(text),torch.arange(text,text+5),torch.arange(text+old_audio_t,text+old_audio_t+5),torch.tensor([text+2*old_audio_t])])
    nv=x['initial_video'].numel()
    n=x['step_noise'][0]
    noise_v=n[:nv].reshape_as(x['initial_video'])[:,:,:1,:2,:2].flatten()
    noise_a=n[nv:].reshape_as(x['initial_audio'])[:,:,:,:5].flatten()
    data=dict(initial_video=video,initial_audio=audio,text_states=x['text_states'],sigmas=torch.cat([x['sigmas'][:2],torch.zeros(1)]),
        times=x['times'][:2].contiguous(),row_mod=x['row_mod'][:2,indices].contiguous(),positions=x['positions'][indices].contiguous(),
        step_noise=torch.cat([noise_v,noise_a]).unsqueeze(0))
    args.destination.mkdir(parents=True,exist_ok=True)
    save_file(data,str(args.destination/'inputs.safetensors'))


if __name__=='__main__':
    main()
