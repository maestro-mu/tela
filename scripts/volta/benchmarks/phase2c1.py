#!/usr/bin/env python3
"""Same-device old/new leaf A/B and typed raw component measurements."""
import argparse
import ctypes as C
import datetime
import hashlib
import math
from pathlib import Path
import statistics
import subprocess
import time

import torch

from candidates import bind, pointer, stream
from common import environment, save, telemetry
from compare_phase2c import error, finite_all, operands, oracle, timed
from compare_attention import lse_contract


def dense_library(path):
    p, i = C.c_void_p, C.c_int
    return bind(str(path), [("dense_create", [i]*4, p), ("dense_destroy", [p], None),
        ("dense_error", [], C.c_char_p), ("dense_bytes", [p], C.c_size_t),
        ("dense_run", [p]*7+[C.c_size_t,p], i)])


def prepared(length, old, new, rounds):
    q, k, v = [torch.randn(56,length,128,device="cuda",dtype=torch.float16) for _ in range(3)]
    selected, reference, log_ref = oracle(q,k,v,False)
    inputs = operands(q,k,v,2)
    result = dict(length=length,heads=56,dim=128,layout="QKV-strided -> BLHD",sampled_rows=selected,
        oracle="all outputs FP64 for L<=1024; stratified query x full K x all heads otherwise",full_k=True,results={})
    bindings=[]
    try:
        for name, lib in [("phase2c",old),("phase2c1",new)]:
            handle=lib.dense_create(length,length,56,2)
            if not handle:raise RuntimeError(lib.dense_error().decode())
            size=lib.dense_bytes(handle)
            workspace=torch.empty(max(1,size),device="cuda",dtype=torch.uint8)
            out=torch.empty(length,56,128,device="cuda")
            lse=torch.empty(56,length,device="cuda")
            def execute(lib=lib,handle=handle,out=out,lse=lse,workspace=workspace,size=size):
                status=lib.dense_run(handle,*map(pointer,inputs),pointer(out),pointer(lse),pointer(workspace),size,stream())
                if status:raise RuntimeError(lib.dense_error().decode())
            bindings.append((lib,handle,execute,out,lse))
            execute()
            metric=error(out[selected].transpose(0,1),reference)
            log_metric=lse_contract(lse[:,selected],log_ref)
            finite=finite_all(out) and finite_all(lse)
            passed=finite and metric["max_abs"]<.002 and metric["relative_l2"]<.003 and log_metric["lse_passed"]
            result["results"][name]=dict(passed=bool(passed),finite_all=finite,error=metric,**log_metric,workspace_bytes=size,timing=[])
        result["bit_exact"] = bool(torch.equal(bindings[0][3],bindings[1][3]) and torch.equal(bindings[0][4],bindings[1][4]))
        warm,repeats=(1,3) if length>20000 else (3,7)
        for turn in range(rounds):
            for index in ([0,1] if turn%2==0 else [1,0]):
                name=["phase2c","phase2c1"][index]
                result["results"][name]["timing"].append(timed(bindings[index][2],warm,repeats))
        old_s=statistics.median(r["event_ms"]["median"] for r in result["results"]["phase2c"]["timing"])
        new_s=statistics.median(r["event_ms"]["median"] for r in result["results"]["phase2c1"]["timing"])
        result.update(old_ms=old_s,new_ms=new_s,new_over_old=new_s/old_s,
            full_flops=4*56*length*length*128,tflops=4*56*length*length*128/(new_s/1000)/1e12,
            datasheet_efficiency=4*56*length*length*128/(new_s/1000)/112e12,
            prior_empirical_tc_efficiency=4*56*length*length*128/(new_s/1000)/96.334e12,
            empirical_tc_scope="Phase2C ceiling, not measured again in this process; not current SOL",
            minimum_traffic_bytes=length*56*128*10+length*56*4,
            actual_hbm_utilization=None)
        return result
    finally:
        for lib,handle,*_ in bindings:lib.dense_destroy(handle)


def transform(x, norm, rope, selected=None, epsilon=1e-5):
    if selected is not None:x=x[selected]
    x=x.double()
    if norm is not None:x=x/(x.square().mean(-1,keepdim=True)+epsilon).sqrt()*norm.double()
    if rope is not None:
        table=(rope[selected] if selected is not None else rope).double()
        pairs=table.shape[-2]
        a,b=x[...,:pairs].clone(),x[...,pairs:2*pairs].clone()
        if table.shape[-1]==2:
            x[...,:pairs]=table[...,0]*a-table[...,1]*b
            x[...,pairs:2*pairs]=table[...,1]*a+table[...,0]*b
        else:
            x[...,:pairs]=table[...,0]*a+table[...,1]*b
            x[...,pairs:2*pairs]=table[...,2]*a+table[...,3]*b
    return x


def raw_oracle(inputs,norm,rope,causal,epsilon):
    q,k,v=inputs
    queries,heads,dim=q.shape
    keys,kv_heads,_=k.shape
    rows=list(range(queries)) if queries<=1024 else sorted({0,queries//4,queries//2,3*queries//4,queries-1})
    y=torch.empty(heads,len(rows),dim,device="cuda",dtype=torch.float64)
    lse=torch.empty(heads,len(rows),device="cuda",dtype=torch.float64)
    for head in range(heads):
        kv=head//(heads//kv_heads)
        score=transform(q[:,head],norm,rope,rows,epsilon)@transform(k[:,kv],norm,rope,epsilon=epsilon).T/math.sqrt(dim)
        if causal:score.masked_fill_(torch.arange(keys,device="cuda")[None,:]>torch.tensor(rows,device="cuda")[:,None],-torch.inf)
        y[head]=score.softmax(-1)@v[:,kv].double()
        lse[head]=score.logsumexp(-1)
    return rows,y,lse


def component(length,lib,rounds,heads=56,kv_heads=56,dim=128,causal=False,normed=True,pairs=48,family="h3",weighted=True):
    row=(heads+2*kv_heads)*dim
    backing=torch.randn(length,row,device="cuda",dtype=torch.float16).float()
    inputs=[backing[:,:heads*dim].view(length,heads,dim),
        backing[:,heads*dim:(heads+kv_heads)*dim].view(length,kv_heads,dim),
        backing[:,(heads+kv_heads)*dim:].view(length,kv_heads,dim)]
    norm=torch.ones(dim,device="cuda",dtype=torch.bfloat16) if normed else None
    epsilon=1e-6 if family.startswith("qwen-lm") else 1e-5
    split=family!="h3"
    rope=None
    if pairs:
        angle=(torch.arange(length,device="cuda")[:,None]+1)*(torch.arange(pairs,device="cuda")[None,:]+1)*.0009765625
        rope=(torch.stack((angle.cos(),angle.sin()),-1) if split else
              torch.stack((angle.cos(),-angle.sin(),angle.sin(),angle.cos()),-1).bfloat16())
    out=torch.empty(length,heads,dim,device="cuda")
    lse=torch.empty(heads,length,device="cuda")
    admission=torch.empty(1,device="cuda",dtype=torch.int32)
    creator=lib.component_create_split_f32 if split else lib.component_create_f32
    extra=[epsilon if normed else 0.] if split else []
    handle=creator(length,length,heads,kv_heads,dim,int(causal),*map(pointer,inputs),
        pointer(out),pointer(lse),pointer(admission),pointer(norm) if norm is not None and weighted else None,
        pointer(rope) if rope is not None else None,pairs,*extra,stream())
    if not handle:raise RuntimeError(lib.component_error().decode())
    try:
        size=lib.component_bytes(handle)
        scratch=torch.empty(size,device="cuda",dtype=torch.uint8)
        events=[torch.cuda.Event(enable_timing=True) for _ in range(5)]
        for event in events:event.record()
        def execute():
            status=lib.component_run(handle,pointer(scratch),size,stream(),*[C.c_void_p(e.cuda_event) for e in events[1:]])
            if status:raise RuntimeError(lib.component_error().decode())
        execute()
        torch.cuda.synchronize()
        code=int(admission.item())
        if code:raise RuntimeError(f"raw admission={code}; family={family}; L={length}")
        rows,reference,log_ref=raw_oracle(inputs,norm,rope,causal,epsilon)
        metrics=error(out[rows].transpose(0,1),reference)
        lse_error=float((lse[:,rows].double()-log_ref).abs().max())
        head_metrics=[error(out[rows,h],reference[h]) for h in range(heads)]
        finite=finite_all(out) and finite_all(lse)
        passed=finite and all(m["max_abs"]<.004 and m["relative_l2"]<.004 for m in head_metrics) and lse_error<.005
        timings=[]
        warm,repeats=(1,3) if length>20000 else (3,7)
        for turn in range(rounds):
            for _ in range(warm):execute()
            torch.cuda.synchronize()
            values=[]
            before=telemetry()
            for _ in range(repeats):
                start=time.perf_counter()
                events[0].record()
                execute()
                events[-1].synchronize()
                values.append(dict(total_ms=events[0].elapsed_time(events[-1]),wall_ms=1000*(time.perf_counter()-start),
                    transform_ms=events[0].elapsed_time(events[1]),range_prepare_ms=events[1].elapsed_time(events[2]),
                    attention_ms=events[2].elapsed_time(events[3]),finish_ms=events[3].elapsed_time(events[4])))
            timings.append(dict(warmup=warm,count=repeats,samples=values,gpu_before=before,gpu_after=telemetry()))
        result=dict(length=length,heads=heads,kv_heads=kv_heads,dim=dim,causal=causal,family=family,
            layout="FP32 packed QKV -> padded half -> FP32 BLHD",norm=("weighted" if weighted else "unweighted")+f" RMS eps{epsilon}" if normed else None,
            rope=("precomputed float2 split-half table" if split else "precomputed BF16 2x2 split-half table") if pairs else None,rope_pairs=pairs,
            synthetic_activation="half representable FP32 fixture, not real model activation",
            passed=bool(passed),admission=code,finite_all=finite,error=metrics,lse_abs=lse_error,head_errors=head_metrics,
            sampled_rows=rows,full_k=True,workspace_bytes=size,raw_qkv_bytes=backing.numel()*backing.element_size(),
            external_output_bytes=out.numel()*out.element_size()+lse.numel()*lse.element_size(),
            minimum_live_bytes=size+backing.numel()*backing.element_size()+out.numel()*out.element_size()+lse.numel()*lse.element_size(),
            timing=timings,stages_ms={key:statistics.median(v[key] for run in timings for v in run["samples"])
                for key in values[0]},torch_peak_allocated_bytes=torch.cuda.max_memory_allocated())
        cast=torch.empty_like(out,dtype=torch.bfloat16)
        result["bf16_output_cast"]=timed(lambda:cast.copy_(out),warm,repeats)
        result["bf16_cast_scope"]="separate torch adapter, production BF16 adapter verified by C++ oracle"
        return result
    finally:lib.component_destroy(handle)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build",type=Path,default=Path("build-volta-component"))
    parser.add_argument("--old-library",type=Path,default=Path("build-volta-phase2c/libdense.so"))
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--lengths",nargs="+",type=int,default=[128,512,1024,4096,16384,30801,34457,31222,34878,75626])
    parser.add_argument("--rounds",type=int,default=2)
    parser.add_argument("--shapes",action="store_true")
    args=parser.parse_args()
    if args.rounds<2 or any(n<=0 for n in args.lengths):parser.error("positive L and >=2 rounds required")
    paths=[Path(p) for p in ["native/CMakeLists.txt","native/cmake/VoltaDense.cmake",
        "native/src/kernels/attn/compat.h","native/src/kernels/attn/compat.cu","native/src/kernels/attn/compat.cpp",
        "scripts/volta/benchmarks/common.py","scripts/volta/benchmarks/candidates.py",
        "scripts/volta/benchmarks/compare_phase2c.py","scripts/volta/benchmarks/compare_attention.py",
        "scripts/volta/benchmarks/dense_adapter.cpp"]]
    paths+=sorted(Path("native/src/kernels/attn/compat").glob("*"))
    paths+=sorted(Path("scripts/volta/benchmarks").glob("*component*"))+[Path(__file__)]
    files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.is_file()}
    report=dict(utc_start=datetime.datetime.now(datetime.timezone.utc).isoformat(),environment=environment(),
        git_head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),source_sha256=files,
        binary_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [args.old_library,args.build/"libdense.so",args.build/"libcomponent.so"]},
        seed=702026,scope="isolated production components, no model render; old/new same values and alternating rounds",prepared=[],raw=[],shapes=[])
    p,i=C.c_void_p,C.c_int
    lib=bind(str(args.build/"libcomponent.so"),[("component_create_f32",[i]*6+[p]*8+[i,p],p),
        ("component_create_split_f32",[i]*6+[p]*8+[i,C.c_float,p],p),
        ("component_error",[],C.c_char_p),("component_bytes",[p],C.c_size_t),("component_destroy",[p],None),
        ("component_run",[p,p,C.c_size_t]+[p]*5,i)])
    old,new=dense_library(args.old_library),dense_library(args.build/"libdense.so")
    torch.manual_seed(702026)
    for length in args.lengths:
        report["prepared"].append(prepared(length,old,new,args.rounds))
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        report["raw"].append(component(length,lib,args.rounds))
        torch.cuda.empty_cache()
        save(args.output,report)
        print(length,report["prepared"][-1]["new_over_old"],report["raw"][-1]["stages_ms"],flush=True)
    if args.shapes:
        for family,h,kh,d,causal,normed,pairs in [("qwen-lm-shape",64,8,128,True,True,64),
                ("qwen-vision-shape",16,16,72,False,False,36),("video-vae-shape",32,32,64,False,True,24),
                ("image-vae-shape",16,16,64,False,True,16)]:
            report["shapes"].append(component(1024,lib,args.rounds,h,kh,d,causal,normed,pairs,family,not family.endswith("vae-shape")))
            torch.cuda.empty_cache()
            save(args.output,report)
    report["status"]="passed" if all(c["passed"] for r in report["prepared"] for c in r["results"].values()) and all(r["passed"] for r in report["raw"]+report["shapes"]) else "failed"
    report["utc_end"]=datetime.datetime.now(datetime.timezone.utc).isoformat()
    save(args.output,report)
    if report["status"]!="passed":raise RuntimeError("numerical gate failed")


if __name__=="__main__":
    with torch.inference_mode():main()
