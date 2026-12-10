#!/usr/bin/env python3
"""Bit-exact old/new production API proof for power-of-two and prepared-scale changes."""
import argparse
import hashlib
from pathlib import Path

import torch

from common import environment, save
from rework_gemm import Production


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    torch.manual_seed(702026)
    paths=[Path("build-volta-rework/liba16-before.so"),Path("build-volta-rework/liba16.so")]
    out=dict(environment=environment(),libraries={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},results=[])
    for coded in [False,True]:
        for bf16 in [False,True]:
            for gain in [1.,200000.,2.**-130]:
                k=256 if coded else 513
                x=torch.randn(17,k,device="cuda")*gain
                if bf16:x=x.bfloat16()
                w=torch.randint(-128,128,(31,k),device="cuda",dtype=torch.int8) if coded else torch.randn(31,k,device="cuda").bfloat16()
                scale=torch.linspace(.001,.03,31,device="cuda") if coded else None
                bias=torch.randn(31,device="cuda").bfloat16()
                before=Production(x,w,scale,bias,7,0,str(paths[0]))
                after=Production(x,w,scale,bias,7,0,str(paths[1]))
                try:
                    before.run();after.run()
                    same=torch.equal(before.y.view(torch.int32),after.y.view(torch.int32)) and torch.equal(before.status,after.status)
                    out["results"].append(dict(coded=coded,bf16_input=bf16,gain=gain,bit_exact=bool(same),
                        status=int(after.status.item())))
                    if not same:raise RuntimeError("power-scale optimization changed production output bits")
                finally:torch.cuda.synchronize();before.close();after.close();del before,after
    out["passed"]=all(r["bit_exact"] for r in out["results"])
    save(args.output,out)


if __name__=="__main__":
    with torch.inference_mode():main()
