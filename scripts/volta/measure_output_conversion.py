#!/usr/bin/env python3
"""Actual H56/d128 output conversion costs for candidate dtype boundaries."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent/"benchmarks"))
import torch
from common import environment, measure, prepare_gpu, save
from candidates import Libraries,pointer,stream
from compare_gemm import accepted,inputs,metrics,sample_rows


def norm_bridge(libs,m):
    x=inputs(m,5376);bf=x.bfloat16();wide=torch.empty_like(x);y=torch.empty_like(x);stored=torch.empty_like(bf)
    def normalize(z):
        libs.check(libs.candidate.candidate_norm(pointer(z),0,pointer(y),m,5376,0,1e-6,stream()))
    def fp32():normalize(x)
    def mixed():wide.copy_(bf);normalize(wide)
    def storage():mixed();stored.copy_(y)
    rows=sample_rows(m)
    fp32();a=x[rows].double();reference=a/torch.sqrt(a.square().mean(-1,keepdim=True)+1e-6)
    direct=metrics(y[rows],reference)
    mixed();a=bf[rows].double();reference=a/torch.sqrt(a.square().mean(-1,keepdim=True)+1e-6)
    bridge=metrics(y[rows],reference)
    return dict(m=m,k=5376,passed=accepted(direct,2e-5) and accepted(bridge,2e-5),fp32_error=direct,bf16_input_error=bridge,
        timings={name:measure(fn,10 if m==4096 else 3,30 if m==4096 else 5) for name,fn in
                 [("fp32_state",fp32),("bf16_input_fp32_output",mixed),("bf16_storage_roundtrip",storage)]})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    prepare_gpu()
    torch.manual_seed(702026)
    libs=Libraries()
    out=dict(environment=environment(),results=[],norm_bridge=[])
    for rows in [4096,30801,34457,31222,34878,75626]:
        x=torch.randn(rows,56*128,device="cuda")
        half=x.half()
        y=torch.empty_like(x)
        bf=torch.empty_like(x,dtype=torch.bfloat16)
        timings={name:measure(fn,10 if rows==4096 else 3,30 if rows==4096 else 5) for name,fn in [
            ("fp32_to_bf16",lambda:bf.copy_(x)),("fp16_to_bf16",lambda:bf.copy_(half)),
            ("fp16_to_fp32",lambda:y.copy_(half))]}
        out["results"].append(dict(m=rows,heads=56,dim=128,passed=bool(bf.isfinite().all() and y.isfinite().all()),
            timings=timings,traffic_bytes=dict(fp32_to_bf16=6*x.numel(),fp16_to_bf16=4*x.numel(),fp16_to_fp32=6*x.numel())))
        save(args.output,out)
        del x,half,y,bf
        torch.cuda.empty_cache()
        out["norm_bridge"].append(norm_bridge(libs,rows))
        save(args.output,out)
        torch.cuda.empty_cache()


if __name__=="__main__":
    with torch.inference_mode():main()
