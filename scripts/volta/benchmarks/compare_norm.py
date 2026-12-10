#!/usr/bin/env python3
"""FP32 state vs BF16 storage bridges, peak-scaled norms, QK normalization and scaled V."""
import argparse

import torch

from candidates import Libraries, pointer, stream
from common import environment, measure, prepare_gpu, save, telemetry
from compare_gemm import accepted, inputs, metrics


def norm(libs,x,weight,y,center=False,candidate=False):
    fn=libs.candidate.candidate_norm if candidate else libs.prior.prior_norm
    libs.check(fn(pointer(x),pointer(weight),pointer(y),*x.shape,int(center),1e-6,stream()),
               "candidate" if candidate else "prior")


def oracle(libs):
    rows=[]
    for center in [False,True]:
        for kind in ["normal","large","zero","constant","subnormal","mixed","nan","inf"]:
            x=torch.randn(9,129,device="cuda")
            if kind=="large": x*=1e30
            if kind=="zero": x.zero_()
            if kind=="constant": x.fill_(1e30)
            if kind=="subnormal": x.fill_(torch.finfo(torch.float32).tiny/8)
            if kind=="mixed": x[:,0]=1e30; x[:,1]=1e-30
            if kind=="nan": x[0,0]=torch.nan
            if kind=="inf": x[0,0]=torch.inf
            y=torch.empty_like(x)
            norm(libs,x,None,y,center)
            if kind in {"nan","inf"}:
                prior_isolated=bool(y[0].isnan().all() and y[1:].isfinite().all())
                norm(libs,x,None,y,center,candidate=True)
                isolated=bool(y[0].isnan().all() and y[1:].isfinite().all())
                rows.append(dict(kind=kind,center=center,prior_isolated=prior_isolated,
                    candidate_passed=isolated,status="nonfinite row propagation and isolation"))
                continue
            z=x.double()
            if center: z-=z.mean(-1,keepdim=True)
            ref=z/torch.sqrt(z.square().mean(-1,keepdim=True)+1e-6)
            err=metrics(y,ref)
            norm(libs,x,None,y,center,candidate=True)
            improved=metrics(y,ref)
            rows.append(dict(kind=kind,center=center,error=err,
                passed=accepted(err,2e-5),candidate_error=improved,candidate_passed=accepted(improved,2e-5),
                near_zero_max_abs=err["near_zero_max_abs"]))
    return rows


def benchmark(libs,m,k):
    x=inputs(m,k)
    weight=(torch.randn(k,device="cuda")*.1+1).bfloat16()
    bf=x.bfloat16()
    widened=torch.empty_like(x)
    y=torch.empty_like(x)
    stored=torch.empty_like(bf)
    def fp32(): norm(libs,x,weight,y)
    def candidate(): norm(libs,x,weight,y,candidate=True)
    def mixed():
        widened.copy_(bf)
        norm(libs,widened,weight,y)
    def storage():
        mixed()
        stored.copy_(y)
    rows=sorted({0,m//2,m-1})
    reference=x[rows].double()/torch.sqrt(x[rows].double().square().mean(-1,keepdim=True)+1e-6)*weight.double()
    fp32()
    err=metrics(y[rows],reference)
    mixed()
    bf_ref=bf[rows].double()/torch.sqrt(bf[rows].double().square().mean(-1,keepdim=True)+1e-6)*weight.double()
    mixed_err=metrics(y[rows],bf_ref)
    storage_err=metrics(y[rows],reference)
    candidate()
    candidate_err=metrics(y[rows],reference)
    warm,repeats=(3,5) if m>4096 else (10,30)
    timings={name:measure(fn,warm,repeats) for name,fn in [("fp32_state",fp32),("candidate_fp32",candidate),("bf16_input_fp32_output",mixed),
                                                       ("bf16_storage_roundtrip",storage)]}
    return dict(m=m,k=k,error=err,mixed_error=mixed_err,bf16_input_difference=storage_err,
        candidate_error=candidate_err,
        passed=accepted(err,2e-5) and accepted(mixed_err,2e-5) and accepted(candidate_err,2e-5),
        timings=timings,minimum_traffic_bytes=dict(fp32_state=8*m*k,bf16_input_fp32_output=14*m*k,
                                                bf16_storage_roundtrip=20*m*k),telemetry_after=telemetry())


def prepare(libs,m):
    h,d=56,128
    x=torch.randn(m,3*h*d,device="cuda")
    # V head gains span the regimes that direct half conversion cannot represent.
    gains=torch.tensor([0.,1e-18,1.,1e18],device="cuda")[torch.arange(h,device="cuda")%4]
    x[:,2*h*d:].view(m,h,d).mul_(gains[None,:,None])
    q,k,v=[torch.empty(m,h,d,device="cuda",dtype=torch.float16) for _ in range(3)]
    peak=torch.empty(h,device="cuda")
    def call():
        libs.check(libs.prior.prior_prepare(pointer(x),pointer(q),pointer(k),pointer(v),pointer(peak),
            0,0,m,h,d,stream()),"prior")
    call()
    indices=sorted({0,m//2,m-1})
    a=x[indices,:h*d].reshape(-1,h,d).double()
    ref=a/torch.sqrt(a.square().mean(-1,keepdim=True)+1e-6)
    qerr=metrics(q[indices],ref)
    scales=torch.where(peak>0,(peak/32768).clamp_min(torch.finfo(torch.float32).tiny),1.)
    verr=metrics(v[indices].double()*scales[None,:,None],x[indices,2*h*d:].reshape(-1,h,d).double())
    return dict(m=m,heads=h,dim=d,q_error=qerr,v_restore_error=verr,
        passed=accepted(qerr,.002) and accepted(verr,.002),
        timing=measure(call,3 if m>4096 else 10,5 if m>4096 else 30),
        scope="FP32 packed QKV -> weighted-free QK norm + per-KV-head scaled V; no RoPE or attention",
        scales=scales.tolist(),minimum_traffic_bytes=18*m*h*d)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    prepare_gpu()
    torch.manual_seed(702026)
    libs=Libraries()
    out=dict(environment=environment(),oracle=oracle(libs),results=[],prepare=[])
    save(args.output,out)
    for m in ([129] if args.smoke else [1024,4096,30801,34457]):
        out["results"].append(benchmark(libs,m,5376))
        out["results"].append(benchmark(libs,m*56,128))
        out["prepare"].append(prepare(libs,m))
        save(args.output,out)
        print(m,out["results"][-2]["timings"]["fp32_state"]["event_ms"]["median"],flush=True)
        torch.cuda.empty_cache()


if __name__=="__main__":
    with torch.inference_mode(): main()
