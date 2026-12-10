#!/usr/bin/env python3
"""Restricted row versus K32 scaling experiment; no claim of a fused TC port."""
import argparse

import torch

from candidates import Libraries, Projection
from common import environment, measure, save
from compare_gemm import metrics
from rework_gemm import Production, benchmark
from compare_gemm import inputs, rotation
from native import Plan


def tile_scaled(x, w, libs, tile=32):
    out = torch.zeros(x.shape[0], w.shape[0], device=x.device)
    workspace=torch.empty(32*1024**2,device=x.device,dtype=torch.uint8)
    product=torch.empty_like(out)
    plans={inner:Plan(libs.gemm,len(x),len(w),inner,inner) for inner in {min(tile,x.shape[1]-start) for start in range(0,x.shape[1],tile)}}
    try:
        for start in range(0, x.shape[1], tile):
            a, b = x[:,start:start+tile], w[:,start:start+tile].float()
            ae = torch.frexp(a.abs().amax(-1,keepdim=True))[1] - 14
            be = torch.frexp(b.abs().amax(-1,keepdim=True))[1] - 14
            ah, bh = torch.ldexp(a,-ae).half(), torch.ldexp(b,-be).half()
            plans[ah.shape[1]].run(ah,bh,product,workspace)
            out += torch.ldexp(product, ae+be.T)
        return out
    finally:
        torch.cuda.synchronize()
        for plan in plans.values():plan.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    torch.manual_seed(702026)
    libs=Libraries()
    results=[]
    for same_tile in [False,True]:
        x=torch.zeros(3,256,device="cuda")
        x[:,0],x[:,1]=199680.,-199680.
        if same_tile: x[:,2:32]=1.0013580322265625e-5
        else: x[:,32:]=1.0013580322265625e-5
        w=torch.ones(8,256,device="cuda",dtype=torch.bfloat16)
        ref=x.double()@w.double().T
        p=Production(x,w,None,None,2,0)
        old=Projection(libs,x,w,None,None,chunk=2)
        try:
            p.run(); old.run()
            tile=tile_scaled(x,w,libs)
            results.append(dict(same_tile=same_tile,reference=ref[0,0].item(),
                production_status=p.status.item(),production_poison=bool(p.y.isnan().all()),
                unguarded_row_error=metrics(old.y,ref),tile_error=metrics(tile,ref),
                tile_scope="unfused K32 cuBLASLt half operands/FP32 partial output and scale restoration; includes allocations/planning; precision probe only",
                row_timing=measure(p.run,2,5),tile_timing=measure(lambda:tile_scaled(x,w,libs),2,5)))
        finally:
            torch.cuda.synchronize();p.close();old.close()
    out=dict(environment=environment(),prior_art="PR235 K-tile scale/restore principle; no sm75 instruction reuse",
        probes=results,w16=[])
    save(args.output,out)
    for m in [128,4096,30801,34457]:
        x=inputs(m,5376).bfloat16().float()
        w=(torch.randn(5376,5376,device="cuda")*.02).bfloat16()
        for chunk in [1024,4096]:
            row=benchmark(libs,None,x,w,None,None,"w16a16",chunk,rotation())
            out["w16"].append(row);save(args.output,out)
        del x,w
        torch.cuda.empty_cache()


if __name__=="__main__":
    with torch.inference_mode():main()
