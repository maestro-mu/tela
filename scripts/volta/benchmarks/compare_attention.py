#!/usr/bin/env python3
"""Full-head CUTLASS/WMMA A/B on identical half operands; no quadratic allocation."""
import argparse
import math

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from candidates import Libraries, pointer, stream
from common import environment, measure, prepare_gpu, save, telemetry
from compare_gemm import accepted, metrics


def lse_contract(actual,reference):
    finite=torch.isfinite(reference)
    valid=bool((finite|torch.isneginf(reference)).all() and actual[finite].isfinite().all())
    empty=bool(torch.isneginf(actual[~finite]).all())
    delta=(actual-reference)[finite].abs()
    error=float(delta.max()) if delta.numel() and valid else (0. if valid else None)
    return dict(lse_max_abs=error,lse_finite=valid,empty_lse_negative_inf=empty,
                lse_passed=valid and empty and error<1e-4)


def case(libs,qrows,krows,heads=56,kv_heads=56,dim=128,causal=False,valid_keys=-1,timing=True):
    q=torch.randn(heads,qrows,dim,device="cuda",dtype=torch.float16)
    k,v=[torch.randn(kv_heads,krows,dim,device="cuda",dtype=torch.float16) for _ in range(2)]
    xr=sorted({0,qrows//2,qrows-1})
    kk,vv=[t.repeat_interleave(heads//kv_heads,0).double() for t in (k,v)]
    scores=q[:,xr].double()@kk.transpose(-1,-2)/math.sqrt(dim)
    if causal:
        scores.masked_fill_(torch.arange(krows,device="cuda")[None,None,:]>
                            torch.tensor(xr,device="cuda")[None,:,None],-torch.inf)
    if valid_keys>=0:
        scores[...,valid_keys:]=-torch.inf
    reference=scores.softmax(-1).nan_to_num()@vv
    lse_ref=torch.logsumexp(scores,-1)
    del kk,vv,scores
    results=[]
    for packed in [0,1,2]:
        operands=[t.transpose(0,1).contiguous() for t in (q,k,v)] if packed else [q,k,v]
        layout=["BHLD","BLHD","QKV-strided"][packed]
        if packed==2:
            backing=torch.empty(max(qrows,krows),(heads+2*kv_heads)*dim,device="cuda",dtype=torch.float16)
            views=[backing[:qrows,:heads*dim].view(qrows,heads,dim),
                   backing[:krows,heads*dim:(heads+kv_heads)*dim].view(krows,kv_heads,dim),
                   backing[:krows,(heads+kv_heads)*dim:].view(krows,kv_heads,dim)]
            for dst,src in zip(views,operands):dst.copy_(src)
            operands=views
        output=torch.empty((qrows,heads,dim) if packed else (heads,qrows,dim),device="cuda")
        lse=torch.empty(heads,qrows,device="cuda")
        def prior():
            libs.check(libs.prior.prior_attention(*map(pointer,operands),pointer(output),pointer(lse),
                qrows,krows,heads,kv_heads,dim,int(packed),int(causal),valid_keys,stream()),"prior")
            return output
        prior()
        got=output[xr].transpose(0,1) if packed else output[:,xr]
        err=metrics(got,reference)
        contract=lse_contract(lse[:,xr],lse_ref)
        empty_output=valid_keys!=0 or bool(output.eq(0).all())
        record=dict(backend="tlsneo_wmma",packed=bool(packed),input_layout=layout,error=err,
            half_output_error=metrics(got.half(),reference),
            **contract,empty_output_zero=empty_output,
            passed=accepted(err,.002,.003) and contract["lse_passed"] and empty_output,
            output_dtype="FP32",workspace_bytes=lse.numel()*4,
            output_bytes=output.numel()*4)
        warm,repeats=(3,5) if max(qrows,krows)>20000 else (10,30)
        if timing: record["timing"]=measure(prior,warm,repeats)
        results.append(record)
        # CUTLASS sees views of exactly the same backing values.
        views=[t.transpose(0,1).unsqueeze(0) if packed else t.unsqueeze(0) for t in operands]
        if heads!=kv_heads:
            views=[views[0],*[t.repeat_interleave(heads//kv_heads,1) for t in views[1:]]]
        bias=None
        if valid_keys>=0:
            bias=torch.zeros(1,heads,qrows,math.ceil(krows/8)*8,device="cuda",dtype=torch.float16)[...,:krows]
            bias[...,valid_keys:]=-torch.inf
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            def cutlass():
                y=F.scaled_dot_product_attention(*views,attn_mask=bias,is_causal=causal)
                return y.transpose(1,2).contiguous() if packed else y
            y=cutlass()
            got=y[0,xr].transpose(0,1) if packed else y[0,:,xr]
            err=metrics(got,reference)
            record=dict(backend="pytorch_cutlass_sm70",packed=bool(packed),input_layout=layout,error=err,
                passed=accepted(err,.002,.003),
                output_dtype="FP16",scope="kernel + output BLHD copy when packed; no norm/RoPE")
            if timing: record["timing"]=measure(cutlass,warm,repeats)
            results.append(record)
            if timing:
                def cutlass_fp32(): return cutlass().float()
                results.append(dict(backend="pytorch_cutlass_fp32_output",packed=bool(packed),input_layout=layout,
                    timing=measure(cutlass_fp32,warm,repeats),passed=record["passed"],
                    output_dtype="FP32",scope="same CUTLASS result with explicit FP16->FP32 output conversion"))
        if timing and packed:
            targets=[torch.empty_like(q),torch.empty_like(k),torch.empty_like(v)]
            def copy_only():
                for dst,src in zip(targets,operands): dst.copy_(src.transpose(0,1))
            results.append(dict(backend="copy_only_blhd_to_bhld",input_layout=layout,timing=measure(copy_only,warm,repeats),
                                traffic_bytes=sum(t.numel()*t.element_size()*2 for t in operands)))
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                def prepare_inclusive():
                    copy_only()
                    return F.scaled_dot_product_attention(*[t[None] for t in targets]).transpose(1,2).contiguous()
                results.append(dict(backend="cutlass_copy_prepare_inclusive",input_layout=layout,timing=measure(prepare_inclusive,warm,repeats)))
    return dict(q=qrows,k=krows,heads=heads,kv_heads=kv_heads,dim=dim,causal=causal,
                valid_keys=valid_keys,sampled_rows=xr,full_k=True,results=results,telemetry_after=telemetry())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True)
    parser.add_argument("--lengths",nargs="+",type=int,default=[4096,16384,30801,34457,75626])
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    prepare_gpu()
    torch.manual_seed(702026)
    libs=Libraries()
    out=dict(environment=environment(),prior_sha="b61a7fbb425650accaa0a1021a055ed4b0e5dd17",oracle=[],results=[])
    for q,k,h,kv,d,causal,valid in [(17,31,4,2,128,False,-1),(129,131,2,2,64,True,-1),
            (17,31,2,2,72,False,0),(17,31,2,2,128,False,28)]:
        out["oracle"].append(case(libs,q,k,h,kv,d,causal,valid,False))
    save(args.output,out)
    for length in ([256] if args.smoke else args.lengths):
        result=case(libs,length,length)
        out["results"].append(result)
        save(args.output,out)
        for row in result["results"]:
            print(length,row["backend"],row.get("packed"),row["timing"]["event_ms"]["median"],row.get("passed"),flush=True)
        torch.cuda.empty_cache()


if __name__=="__main__":
    with torch.inference_mode(): main()
