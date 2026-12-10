#!/usr/bin/env python3
"""Separate output-dtype experiment after the full FP32-output comparison."""
import argparse
from pathlib import Path

import torch
from safetensors import safe_open

from candidates import Libraries, Projection
from common import environment, measure, prepare_gpu, save
from compare_gemm import MATRICES, STEMS, accepted, inputs, metrics, references, rotation, sample_rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--rows",type=int,nargs="+",default=[4096,30801,34457,31222,34878,75626])
    args=parser.parse_args()
    prepare_gpu()
    torch.manual_seed(702026)
    libs,r=Libraries(),rotation()
    out=dict(environment=environment(),results=[])
    with safe_open(str(args.model),framework="pt",device="cpu") as model:
        for name,(n,k) in MATRICES.items():
            stem="blocks.0."+STEMS[name]
            w=model.get_tensor(stem+".weight").cuda()
            s=model.get_tensor(stem+".weight_scale").flatten().cuda()
            b=model.get_tensor(stem+".bias").bfloat16().cuda() if stem+".bias" in model.keys() else None
            for m in args.rows:
                source=inputs(m,k)
                for bf16 in [False,True]:
                    x=source.bfloat16() if bf16 else source
                    p=Projection(libs,x,w,s,b)
                    try:
                        xr=sample_rows(m)
                        wr=torch.linspace(0,n-1,16,device="cuda").long()
                        ref,_,_=references(x,w,s,b,xr,wr,r)
                        p.run(output_bf16=True)
                        err=metrics(p.ybf[xr][:,wr],ref.bfloat16())
                        warm,repeats=(3,5) if m>4096 else (10,30)
                        timings={name:measure(fn,warm,repeats) for name,fn in [
                            ("warm",lambda:p.run(output_bf16=True)),
                            ("cold",lambda:p.run(cold=True,output_bf16=True))]}
                        p.run()
                        disjoint=torch.empty(m,n,device="cuda",dtype=torch.bfloat16)
                        timings["fp32_to_bf16_only"]=measure(lambda:disjoint.copy_(p.y),warm,repeats)
                        row=dict(name=name,m=m,n=n,k=k,input_dtype=str(x.dtype),output_dtype="BF16",
                            error_bf16_reference=err,passed=accepted(err,.006),
                            timings=timings)
                        out["results"].append(row)
                        save(args.output,out)
                        print(name,m,bf16,timings["cold"]["event_ms"]["median"],row["passed"],flush=True)
                        del disjoint
                    finally:p.close()
                    del p,x
                    torch.cuda.empty_cache()
                del source


if __name__=="__main__":
    with torch.inference_mode():main()
