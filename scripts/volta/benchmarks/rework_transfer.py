#!/usr/bin/env python3
"""Bounded compressed-weight DMA and overlap with a real production projection."""
import argparse

import torch
from safetensors import safe_open

from common import environment, measure, save
from compare_gemm import inputs
from gemm import MATRICES
from rework_gemm import Production


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",required=True)
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    torch.manual_seed(702026)
    count=sum(n*k+4*n for n,k in MATRICES.values())
    host=torch.zeros(count,dtype=torch.uint8,pin_memory=True)
    device=torch.empty(count,device="cuda",dtype=torch.uint8)
    download=torch.empty(count,dtype=torch.uint8,pin_memory=True)
    copy_stream=torch.cuda.Stream()
    with safe_open(args.model,framework="pt",device="cpu") as model:
        stem="blocks.0.mlp.fc1"
        w=model.get_tensor(stem+".weight").cuda()
        scale=model.get_tensor(stem+".weight_scale").flatten().cuda()
    x=inputs(4096,w.shape[1]).bfloat16().float()
    p=Production(x,w,scale,None,4096)
    try:
        p.run()
        if p.status.item()!=0:raise RuntimeError("unqualified compute fixture")
        h2d=measure(lambda:device.copy_(host,non_blocking=True),2,5)
        d2h=measure(lambda:download.copy_(device,non_blocking=True),2,5)
        compute=measure(p.run,2,5)
        begin=torch.cuda.Event()
        copied=torch.cuda.Event()
        def overlap():
            begin.record()
            with torch.cuda.stream(copy_stream):
                copy_stream.wait_event(begin)
                device.copy_(host,non_blocking=True)
                copied.record()
            p.run()
            torch.cuda.current_stream().wait_event(copied)
        overlap_time=measure(overlap,2,5)
        plain=h2d["event_ms"]["median"]
        extra=max(0.,overlap_time["event_ms"]["median"]-compute["event_ms"]["median"])
        out=dict(environment=environment(),bytes=count,pinned_bytes=2*count,
            scope="one compressed DiT-block-equivalent DMA; FC1 M4096; separate streams; not full scheduler/offload proof",
            h2d=h2d,d2h=d2h,compute=compute,overlap=overlap_time,
            h2d_gbs=count/(plain*1e6),d2h_gbs=count/(d2h["event_ms"]["median"]*1e6),
            nonhidden_ms=extra,hidden_ms=max(0.,plain-extra),copy_correct=bool(torch.equal(host,download)))
        save(args.output,out)
    finally:torch.cuda.synchronize();p.close()


if __name__=="__main__":
    with torch.inference_mode():main()
