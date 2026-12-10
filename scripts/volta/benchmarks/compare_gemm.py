#!/usr/bin/env python3
"""Same-device W8A8 / W8A16 comparisons with original-domain weight-only oracles."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from candidates import Libraries, Projection, pointer, stream
from common import environment, measure, prepare_gpu, save, telemetry
from gemm import MATRICES

STEMS = dict(qkv="attn.qkv_proj", out="attn.out_proj", fc1="mlp.fc1", fc2="mlp.fc2")


def rotation(device="cuda"):
    i=torch.arange(256,device=device)[:,None]
    j=torch.arange(256,device=device)[None,:]
    signs=torch.ones(256,256,device=device,dtype=torch.float64)
    for shift in [0,2,4,6]:
        signs *= torch.where(((i>>shift)&3)+((j>>shift)&3)==3,-1.,1.)
    return signs/16


def rotate(x, matrix):
    return (x.reshape(-1,256) @ matrix).reshape_as(x)


def metrics(actual, reference):
    actual,reference=actual.double(),reference.double()
    good=torch.isfinite(actual)&torch.isfinite(reference)
    delta=(actual-reference)[good]
    ref=reference[good]
    zero=(ref.abs()<1e-8)
    return dict(samples=actual.numel(),nan=int(actual.isnan().sum()),inf=int(actual.isinf().sum()),
        finite=bool(good.all()),
        reference_nonfinite=int((~torch.isfinite(reference)).sum()),
        relative_l2=float(delta.norm()/ref.norm().clamp_min(1e-300)),
        max_abs=float(delta.abs().max()) if delta.numel() else None,
        p99_abs=float(torch.quantile(delta.abs(),.99)) if delta.numel() else None,
        near_zero_count=int(zero.sum()),near_zero_max_abs=float(delta[zero].abs().max()) if zero.any() else None)


def accepted(error,relative,max_abs=None):
    return (error["finite"] and error["relative_l2"]<relative
            and (max_abs is None or error["max_abs"]<=max_abs))


def sample_rows(rows):
    return sorted({r for start in [0,max(0,rows//2-4),max(0,rows-8)] for r in range(start,min(rows,start+8))})


def references(x,w,scale,bias,xr,wr,r):
    xx=x[xr].double()
    ww=w[wr].double()
    bb=bias[wr].double() if bias is not None else 0
    if scale is None:
        return xx@ww.T+bb,None,0
    ss=scale[wr].double()
    rotated=rotate(xx,r)
    original=xx@rotate(ww,r).T*ss+bb
    rotated_ref=rotated@ww.T*ss+bb
    xs=rotated.abs().amax(-1,keepdim=True).clamp_min(1e-30)/127
    codes=(rotated/xs).round().clamp(-127,127)
    w8a8=(codes@ww.T)*xs*ss+bb
    identity=float((original-rotated_ref).abs().max())
    return original,w8a8,identity


def inputs(m,k):
    x=torch.randn(m,k,device="cuda",dtype=torch.float32)
    gains=torch.tensor([1.,65536.,.001,128.,.125,4096.,2.,32.],device="cuda")
    x*=gains[torch.arange(m,device="cuda")%8,None]
    return x


def baseline(libs,projection,r,xr,wr,timing=True):
    p=projection
    codes=torch.empty_like(p.x,dtype=torch.int8)
    xs=torch.empty(p.m,device="cuda")
    rf=r.float()
    for offset in range(0,p.m,2048):
        z=rotate(p.x[offset:offset+2048].float(),rf)
        scales=z.abs().amax(-1).clamp_min(1e-30)/127
        codes[offset:offset+len(z)]=(z/scales[:,None]).round().clamp(-127,127).to(torch.int8)
        xs[offset:offset+len(z)]=scales
    del z,scales
    y=torch.empty(p.m,p.n,device="cuda",dtype=torch.bfloat16)
    size=libs.baseline.baseline_bytes(p.m,p.n,p.k)
    if not size:
        raise RuntimeError(libs.baseline.baseline_error().decode())
    scratch=torch.empty(size,device="cuda",dtype=torch.uint8)
    def call():
        libs.check(libs.baseline.baseline_run(pointer(codes),pointer(xs),pointer(p.w),pointer(p.scale),
            pointer(p.bias),pointer(y),p.m,p.n,p.k,pointer(scratch),size,stream()),"baseline")
    call()
    # Integer CPU dot and FP32 scale/RNE reproduce the existing leaf contract.
    dot=codes[xr].cpu().numpy().astype(np.int64) @ p.w[wr].cpu().numpy().astype(np.int64).T
    ref=torch.tensor(dot,device="cuda",dtype=torch.float32)*xs[xr,None]*p.scale[wr]
    if p.bias is not None:
        ref+=p.bias[wr].float()
    sampled=y[xr][:,wr].clone()
    err=metrics(sampled,ref.to(torch.bfloat16))
    result=measure(call,3 if p.m>4096 else 10,5 if p.m>4096 else 30) if timing else {}
    all_finite=bool(y.isfinite().all())
    result.update(error=err,all_outputs_finite=all_finite,
        passed=all_finite and err["finite"] and err["max_abs"]==0,scratch_bytes=size,
        scope="existing Phase2B leaf; prepared INT8 X/row scale; includes W/X cast, splitK+INT64, bias/BF16")
    return result,sampled


def benchmark(libs,x,w,scale,bias,name,r,include_baseline):
    p=Projection(libs,x,w,scale,bias)
    try:
        xr=sample_rows(p.m)
        wr=torch.linspace(0,p.n-1,16,device="cuda").long()
        ref,old,identity=references(x,w,scale,bias,xr,wr,r)
        p.run()
        got=p.y[xr][:,wr].clone()
        candidate_finite=bool(p.y.isfinite().all())
        err=metrics(got,ref)
        bferr=metrics(got.bfloat16(),ref.bfloat16())
        row_errors=[metrics(got[i],ref[i]) for i in range(len(xr))]
        rowerr=max(e["relative_l2"] for e in row_errors)
        warmup,repeats=(3,5) if p.m>4096 else (10,30)
        timings={label:measure(fn,warmup,repeats) for label,fn in [
            ("gemm",p.gemm_only),("activation",p.activation_only),("weight",p.prepare_weight),
            ("epilogue",p.epilogue_only),("warm",p.run),("cold",lambda:p.run(cold=True)),
            ("prior_warm",p.prior),("prior_cold",lambda:p.prior(cold=True))]}
        p.prior()
        prior_error=metrics(p.y[xr][:,wr],ref)
        prior_difference=metrics(p.y[xr][:,wr],got)
        full_finite=bool(p.y.isfinite().all())
        passed=(candidate_finite and full_finite and accepted(err,.002) and all(accepted(e,.004) for e in row_errors)
                and accepted(prior_error,.002))
        out=dict(name=name,m=p.m,n=p.n,k=p.k,input_dtype=str(x.dtype),output_dtype="FP32",
            chunk_rows=p.chunk,tail_rows=p.m%p.chunk,sampled_rows=xr,sampled_columns=wr.tolist(),
            full_k=True,error_weight_only=err,error_bf16_output=bferr,max_row_relative_l2=rowerr,
            original_vs_rotated_fp64_max_abs=identity,
            fp64_w8a8_quantization_diagnostic=metrics(old,ref) if old is not None else None,
            prior_error=prior_error,candidate_vs_prior=prior_difference,all_prior_outputs_finite=full_finite,
            all_candidate_outputs_finite=candidate_finite,
            passed=passed,timings=timings,
            tflops_warm=2*p.m*p.n*p.k/(timings["warm"]["event_ms"]["median"]*1e9),
            live_tensor_bytes=sum(t.numel()*t.element_size() for t in [x,w,p.whalf,p.y,p.product,p.half,
                p.workspace,p.storage,p.scratch]),telemetry_after=telemetry())
        if scale is not None:
            out["baseline"],sampled=baseline(libs,p,r,xr,wr,include_baseline)
            out["error_w8a8_reference"]=metrics(got,sampled)
            out["w8a8_weight_only"]=metrics(sampled,ref)
            out["passed"] &= out["baseline"]["passed"]
        return out
    finally:
        p.close()


def adversarial(libs,r):
    records=[]
    for k in [256,512,5376]:
        for kind in ["normal","outlier","wide","zero","cancellation","subnormal","200000","nan","inf"]:
            x=inputs(9,k)
            if kind=="outlier": x[:,0]=1e12
            if kind=="wide": x[:,0]=1e30; x[:,1]=1e-30
            if kind=="zero": x.zero_()
            if kind=="cancellation": x.fill_(1.); x[:,1::2]=-1.
            if kind=="subnormal": x.fill_(torch.finfo(torch.float32).tiny/8)
            if kind=="200000": x.fill_(200000.); x[:,1::2]=-200000.
            if kind=="nan": x[0,0]=torch.nan
            if kind=="inf": x[0,0]=torch.inf
            w=torch.randint(-128,128,(33,k),device="cuda",dtype=torch.int8)
            s=torch.linspace(.0003,.03,33,device="cuda")
            p=Projection(libs,x,w,s,None,chunk=5)
            try:
                p.run()
                if kind in {"nan","inf"}:
                    passed=bool(p.y[0].isnan().all() and p.y[1:].isfinite().all())
                    records.append(dict(k=k,kind=kind,passed=passed,poisoned_row_isolated=passed))
                else:
                    ref,_,identity=references(x,w,s,None,list(range(9)),list(range(33)),r)
                    err=metrics(p.y,ref)
                    # Underflow loss is an observed limitation; it is never admitted to the fast-path model.
                    passed=accepted(err,.002)
                    records.append(dict(k=k,kind=kind,error=err,passed=passed,
                        original_vs_rotated_fp64_max_abs=identity,requires_guard=not passed))
            finally: p.close()
    rejected=libs.candidate.candidate_prepare(0,0,0,1,257,0,1,stream())
    records.append(dict(kind="non_h256_width",k=257,passed=rejected!=0))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--rows",type=int,nargs="+",default=[1,128,1024,2048,4096,30801,34457,31222,34878,75626])
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    prepare_gpu()
    torch.manual_seed(702026)
    libs,r=Libraries(),rotation()
    with args.model.open("rb") as handle:
        model_hash=hashlib.file_digest(handle,"sha256").hexdigest()
    if model_hash!="9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779":
        raise ValueError("requires the fixed public Ref2VA checkpoint")
    out=dict(environment=environment(),prior_sha="b61a7fbb425650accaa0a1021a055ed4b0e5dd17",
        model=dict(name=args.model.name,bytes=args.model.stat().st_size,
            sha256=model_hash,hash_source="readonly full-file SHA256 before this run"),
        scope="synthetic activations; real block0 weights; no model quality or activation-distribution claim",
        libraries={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path("build-volta-prior").glob("*.so")},
        adversarial=adversarial(libs,r),results=[])
    save(args.output,out)
    with safe_open(str(args.model),framework="pt",device="cpu") as model:
        for name,(n,k) in MATRICES.items():
            stem="blocks.0."+STEMS[name]
            w=model.get_tensor(stem+".weight").cuda()
            scale=model.get_tensor(stem+".weight_scale").flatten().cuda()
            bias=model.get_tensor(stem+".bias").bfloat16().cuda() if stem+".bias" in model.keys() else None
            for m in ([128] if args.smoke else args.rows):
                x=inputs(m,k)
                for bf16 in [False,True]:
                    xx=x.bfloat16() if bf16 else x
                    result=benchmark(libs,xx,w,scale,bias,name,r,not bf16)
                    out["results"].append(result)
                    save(args.output,out)
                    print(name,m,str(xx.dtype),result["tflops_warm"],result["passed"],flush=True)
                    torch.cuda.empty_cache()
                del x,xx
            del w,scale,bias
            torch.cuda.empty_cache()
    # Range-aware W16A16 is an independent synthetic fixed-projection experiment.
    for m in ([128] if args.smoke else [1024,4096,30801,34457]):
        x=inputs(m,5376)
        w=(torch.randn(5376,5376,device="cuda")*.02).bfloat16()
        result=benchmark(libs,x,w,None,None,"w16a16",r,False)
        out["results"].append(result)
        save(args.output,out)
        print("w16a16",m,result["tflops_warm"],result["passed"],flush=True)
        del x,w
        torch.cuda.empty_cache()


if __name__=="__main__":
    with torch.inference_mode(): main()
