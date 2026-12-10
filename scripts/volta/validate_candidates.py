#!/usr/bin/env python3
"""Real small GPU/C ABI gates, suitable for compute-sanitizer and repeated memory profiles."""
import argparse
import gc
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent/"benchmarks"))
import torch

from candidates import Libraries, Projection, pointer, stream
from compare_gemm import accepted, inputs, metrics, references, rotation
from compare_attention import case
from compare_norm import oracle


def scaled_values(libs):
    m,h,d=17,56,128
    x=torch.randn(m,3*h*d,device="cuda")
    x[0,:2*h*d]*=1e30
    gain=torch.tensor([0.,1e-18,1.,1e18],device="cuda")[torch.arange(h,device="cuda")%4]
    x[:,2*h*d:].view(m,h,d).mul_(gain[None,:,None])
    q,k,v=[torch.empty(m,h,d,device="cuda",dtype=torch.float16) for _ in range(3)]
    peak=torch.empty(h,device="cuda")
    libs.check(libs.prior.prior_prepare(pointer(x),pointer(q),pointer(k),pointer(v),pointer(peak),0,0,m,h,d,stream()),"prior")
    scale=torch.where(peak>0,(peak/32768).clamp_min(torch.finfo(torch.float32).tiny),1.)
    original=x[:,2*h*d:].view(m,h,d).double()
    restored=v.double()*scale[None,:,None]
    assert all(accepted(metrics(restored[:,head],original[:,head]),.002) for head in range(h))
    out=torch.empty(m,h,d,device="cuda")
    lse=torch.empty(h,m,device="cuda")
    libs.check(libs.prior.prior_attention(pointer(q),pointer(k),pointer(v),pointer(out),pointer(lse),
        m,m,h,h,d,1,0,-1,stream()),"prior")
    rows=[0,m//2,m-1]
    scores=q.transpose(0,1)[:,rows].double()@k.transpose(0,1).double().transpose(-1,-2)/(d**.5)
    reference=scores.softmax(-1)@original.transpose(0,1)
    actual=out[rows].transpose(0,1).double()*scale[:,None,None]
    assert all(accepted(metrics(actual[head],reference[head]),.002) for head in range(h))
    return h


def validate(libs):
    assert libs.baseline.baseline_bytes(0,33,256)==0
    assert libs.baseline.baseline_error()
    assert libs.baseline.baseline_bytes(1,-33,256)==0
    assert libs.baseline.baseline_bytes(1,33,0)==0
    assert libs.candidate.candidate_prepare(0,0,0,1,257,0,1,0)!=0
    for m,k,eps in [(0,128,1e-6),(1,0,1e-6),(1,128,0.),(1,128,float("nan"))]:
        assert libs.candidate.candidate_norm(0,0,0,m,k,0,eps,0)!=0
    assert libs.prior.prior_norm(0,0,0,1,0,0,1e-6,0)!=0
    assert libs.prior.prior_error()
    r=rotation()
    basis=torch.eye(256,device="cuda")
    half=torch.empty_like(basis,dtype=torch.float16)
    exponent=torch.empty(256,device="cuda",dtype=torch.int32)
    libs.prepare(basis,half,exponent,True)
    assert torch.equal(half.double(),r)
    assert torch.equal(r@r,torch.eye(256,device="cuda",dtype=torch.float64))
    checked=0
    for dtype in [torch.float32,torch.bfloat16]:
        for width,quantized in [(512,True),(129,False)]:
            x=inputs(9,width).to(dtype)
            w=(torch.randint(-128,128,(33,width),device="cuda",dtype=torch.int8) if quantized
               else torch.randn(33,width,device="cuda").bfloat16())
            scale=torch.linspace(.001,.03,33,device="cuda") if quantized else None
            p=Projection(libs,x,w,scale,None,chunk=5)
            try:
                ref,_,_=references(x,w,scale,None,list(range(9)),list(range(33)),r)
                p.run()
                assert accepted(metrics(p.y,ref),.002)
                expected=p.y.clone()
                p.prior()
                assert torch.equal(p.y,expected)
                p.run(output_bf16=True)
                assert accepted(metrics(p.ybf,ref.bfloat16()),.006)
                checked+=1
            finally:p.close()
            p.close()
    norms=oracle(libs)
    assert all(row["candidate_passed"] for row in norms)
    attention=case(libs,17,31,4,2,128,False,-1,False)
    empty=case(libs,17,31,2,2,72,False,0,False)
    assert all(row["passed"] for result in [attention,empty] for row in result["results"])
    v_heads=scaled_values(libs)
    torch.cuda.synchronize()
    return dict(c_abi_invalid_cases=9,basis_cells=65536,projections=checked,norm_cases=len(norms),
                attention_cases=3,scaled_v_head_oracles=v_heads,status="passed")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory",action="store_true")
    args=parser.parse_args()
    torch.manual_seed(702026)
    libs=Libraries()
    result=validate(libs)
    if args.memory:
        gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
        before=torch.cuda.mem_get_info()[0]
        validate(libs)
        gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
        after=torch.cuda.mem_get_info()[0]
        result.update(free_before=before,free_after=after,delta_free=after-before)
        assert after==before
    print(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    with torch.inference_mode():main()
