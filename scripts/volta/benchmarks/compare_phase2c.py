#!/usr/bin/env python3
"""Isolated same-value Volta forward comparison; no model/service changes."""
import argparse
import ctypes as C
import datetime
import hashlib
import math
from pathlib import Path
import shutil
import subprocess
import time

import torch

from candidates import bind, pointer, stream
from common import environment, measure, save, telemetry
from compare_attention import lse_contract


def timed(fn,warm,repeats):
    start=datetime.datetime.now(datetime.timezone.utc).isoformat()
    before=telemetry()
    result=measure(fn,warm,repeats)
    result.update(utc_start=start,utc_end=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  gpu_before=before,gpu_after=telemetry())
    return result


def finite_all(tensor,limit=4*1024**2):
    if limit<=0:raise ValueError("positive scan limit required")
    if tensor.numel()<=limit:return bool(tensor.isfinite().all())
    axis=max(range(tensor.ndim),key=lambda i:tensor.shape[i])
    blocks=(tensor.numel()+limit-1)//limit
    rows=max(1,tensor.shape[axis]//blocks)
    return all(finite_all(part,limit) for part in tensor.split(rows,dim=axis))


def snapshot(output):
    root=Path(output).parent/(Path(output).stem+"-sources")
    files=[Path(p) for p in ["native/CMakeLists.txt","native/cmake/VoltaDense.cmake",
        "native/src/gpu/capability.h","native/src/gpu/capability.cpp","native/tests/volta/dense.cpp",
        "native/tests/volta/contract.cpp","native/src/kernels/attn/compat.cpp","native/src/kernels/attn/compat.cu",
        "native/src/kernels/attn/compat.h","native/src/kernels/attn/compat/layout.h"]]
    files+=list(Path("scripts/volta/benchmarks").glob("*.py"))+list(Path("scripts/volta/benchmarks").glob("*.cpp"))
    files+=list(Path("scripts/volta/benchmarks").glob("*.cu"))+list(Path("scripts/volta/benchmarks").glob("*.sh"))
    hashes={}
    for path in files:
        dest=root/path
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,dest)
        hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    binary={}
    for path in [Path("build-volta-phase2c")/name for name in ["libfa2.so","libcat.so","libdense.so","libroofline.so"]]:
        if path.exists():binary[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(root_source_sha256=hashes,binary_sha256=binary,snapshot=str(root))


def error(actual, reference):
    delta=actual.double()-reference
    return dict(max_abs=float(delta.abs().max()),
                relative_l2=float(delta.norm()/reference.norm().clamp_min(1e-30)),
                p99_abs=float(torch.quantile(delta.abs().flatten(),.99)))


def oracle(q,k,v,causal):
    heads,queries,dim=q.shape
    keys=k.shape[1]
    rows=list(range(queries)) if queries<=1024 else sorted({0,queries//2,queries-1})
    result=torch.empty(heads,len(rows),dim,device="cuda",dtype=torch.float64)
    lse=torch.empty(heads,len(rows),device="cuda",dtype=torch.float64)
    indices=torch.tensor(rows,device="cuda")
    for head in range(heads):
        kh,vh=k[head//(heads//k.shape[0])].double(),v[head//(heads//k.shape[0])].double()
        for begin in range(0,len(rows),32):
            selected=indices[begin:begin+32]
            score=q[head,selected].double()@kh.T/math.sqrt(dim)
            if causal:
                score.masked_fill_(torch.arange(keys,device="cuda")[None,:]>selected[:,None],-torch.inf)
            result[head,begin:begin+32]=score.softmax(-1)@vh
            lse[head,begin:begin+32]=score.logsumexp(-1)
    return rows,result,lse


def operands(q,k,v,layout):
    if layout==0:return [q,k,v]
    values=[t.transpose(0,1) for t in (q,k,v)]
    if layout==1:return [t.contiguous() for t in values]
    heads,queries,dim=q.shape
    kv_heads,keys,_=k.shape
    backing=torch.empty(max(queries,keys),(heads+2*kv_heads)*dim,device="cuda",dtype=q.dtype)
    views=[backing[:queries,:heads*dim].view(queries,heads,dim),
           backing[:keys,heads*dim:(heads+kv_heads)*dim].view(keys,kv_heads,dim),
           backing[:keys,(heads+kv_heads)*dim:].view(keys,kv_heads,dim)]
    for dest,src in zip(views,values):dest.copy_(src)
    return views


def libraries():
    p,i=C.c_void_p,C.c_int
    fa=bind("build-volta-phase2c/libfa2.so",[("fa2_run",[p]*5+[i]*7+[p],i),("fa2_error",[],C.c_char_p)])
    prior=bind("build-volta-prior/libprior.so",[("prior_attention",[p]*5+[i]*8+[p],i),("prior_error",[],C.c_char_p)])
    return fa,prior


def checked(lib,name,status):
    if status:raise RuntimeError(getattr(lib,name+"_error")().decode())


def case(q,k,v,causal,layouts,rounds,timing=True,cat=False,cat32=False,only=None,production=False):
    heads,queries,dim=q.shape
    kv_heads,keys,_=k.shape
    selected,reference,lse_ref=oracle(q,k,v,causal)
    fa,prior=libraries()
    report=dict(q=queries,k=keys,heads=heads,kv_heads=kv_heads,dim=dim,causal=causal,
                mask_alignment="upper_left; causal cases square",sampled_rows=selected,full_k=True,
                flops=4*heads*dim*(queries*keys if not causal else queries*(queries+1)//2),results=[])
    for layout in layouts:
        inputs=operands(q,k,v,layout)
        output=torch.empty((heads,queries,dim) if layout==0 else (queries,heads,dim),device="cuda")
        lse=torch.empty(heads,queries,device="cuda")
        half=torch.empty(queries,heads,dim,device="cuda",dtype=torch.float16)
        fa_lse=torch.empty_like(lse)
        def wmma():
            checked(prior,"prior",prior.prior_attention(*map(pointer,inputs),pointer(output),pointer(lse),
                queries,keys,heads,kv_heads,dim,layout,int(causal),-1,stream()))
            return (output.transpose(0,1) if layout==0 else output),lse
        def fa2():
            checked(fa,"fa2",fa.fa2_run(*map(pointer,inputs),pointer(half),pointer(fa_lse),
                queries,keys,heads,kv_heads,dim,layout,int(causal),stream()))
            return half,fa_lse
        cut_inputs=[(t.transpose(0,1) if layout==0 else t)[None] for t in inputs]
        if heads!=kv_heads:
            cut_inputs=[cut_inputs[0],*[t.repeat_interleave(heads//kv_heads,2) for t in cut_inputs[1:]]]
        def cutlass():
            y,log,*_=torch.ops.aten._efficient_attention_forward(*cut_inputs,None,None,None,None,None,
                0.,int(causal),True,scale=1/math.sqrt(dim))
            return y[0],log[0,:,:queries]
        def fa32():
            y,log=fa2()
            return y.float(),log
        def cut32():
            y,log=cutlass()
            return y.float(),log
        functions=dict(wmma_fp32=wmma,fa2_half=fa2,fa2_cast_fp32=fa32,
                       cutlass_half=cutlass,cutlass_cast_fp32=cut32)
        native=None
        workspace_bytes=None
        if production and dim==128 and heads==kv_heads and not causal:
            p,i=C.c_void_p,C.c_int
            native=bind("build-volta-phase2c/libdense.so",[("dense_create",[i]*4,p),("dense_destroy",[p],None),
                ("dense_error",[],C.c_char_p),("dense_bytes",[p],C.c_size_t),("dense_run",[p]*7+[C.c_size_t,p],i)])
            handle=native.dense_create(queries,keys,heads,layout)
            if not handle:raise RuntimeError(native.dense_error().decode())
            workspace_bytes=native.dense_bytes(handle)
            workspace=torch.empty(max(1,workspace_bytes),device="cuda",dtype=torch.uint8)
            native_out=torch.empty_like(half,dtype=torch.float32)
            native_lse=torch.empty_like(lse)
            def production_dense():
                status=native.dense_run(handle,*map(pointer,inputs),pointer(native_out),pointer(native_lse),pointer(workspace),workspace_bytes,stream())
                if status:raise RuntimeError(native.dense_error().decode())
                return native_out,native_lse
            functions["production_full128"]=production_dense
        if cat and dim==128 and heads==kv_heads and not causal:
            p,i=C.c_void_p,C.c_int
            catlib=bind("build-volta-phase2c/libcat.so",[("cat_run",[p]*4+[i]*4+[p],i)])
            cat_inputs=[t[0].contiguous() for t in cut_inputs]
            cat_output=torch.empty_like(half)
            def cat_forward(tile):
                status=catlib.cat_run(*map(pointer,cat_inputs),pointer(cat_output),queries,keys,heads,tile,stream())
                if status:raise RuntimeError("1Cat CUDA error "+str(status))
                return cat_output,None
            def cat_prepare(tile):
                for dst,src in zip(cat_inputs,cut_inputs):dst.copy_(src[0])
                return cat_forward(tile)
            functions.update(cat_k64=lambda:cat_forward(64),cat_k128=lambda:cat_forward(128),
                cat_k128_prepare=lambda:cat_prepare(128))
            if cat32:
                catlib.cat_run32.argtypes=[p]*5+[i]*3+[p]
                catlib.cat_run32.restype=i
                cat_float=torch.empty_like(half,dtype=torch.float32)
                cat_lse=torch.empty(heads,queries,device="cuda")
                def native32():
                    status=catlib.cat_run32(*map(pointer,cat_inputs),pointer(cat_float),pointer(cat_lse),queries,keys,heads,stream())
                    if status:raise RuntimeError("1Cat FP32 CUDA error "+str(status))
                    return cat_float,cat_lse
                def native32_prepare():
                    for dst,src in zip(cat_inputs,cut_inputs):dst.copy_(src[0])
                    return native32()
                functions.update(cat_fp32_lse=native32,cat_fp32_lse_prepare=native32_prepare)
        if only is not None:functions={name:fn for name,fn in functions.items() if name in only}
        if not functions:continue
        records={}
        for name,fn in functions.items():
            y,log=fn()
            err=error(y[selected].transpose(0,1),reference)
            contract=lse_contract(log[:,selected],lse_ref) if log is not None else dict(lse_passed=None)
            finite=finite_all(y) and (log is None or finite_all(log))
            passed=finite and err["max_abs"]<.002 and err["relative_l2"]<.003 and contract["lse_passed"] is not False
            record=dict(backend=name,input_layout=["BHLD","BLHD","QKV-strided"][layout],
                passed=passed,finite_all=finite,error=err,**contract,output_dtype=str(y.dtype),
                output_bytes=y.numel()*y.element_size(),lse_bytes=log.numel()*log.element_size() if log is not None else 0,
                lse_available=log is not None,
                native_fp32_output=name in {"wmma_fp32","cat_fp32_lse","cat_fp32_lse_prepare","production_full128"},
                workspace_bytes=workspace_bytes if name=="production_full128" else None,
                cutlass_gqa_preexpanded=heads!=kv_heads and name.startswith("cutlass"),
                output_layout="BHLD view as BLHD" if name=="wmma_fp32" and layout==0 else "BLHD",
                output_stride=list(y.stride()),
                timing=[],telemetry_before=telemetry())
            report["results"].append(record)
            records[name]=record
            del y,log
        if timing:
            warm,repeats=(1,3) if max(queries,keys)>20000 else (3,7)
            for turn in range(rounds):
                names=list(functions)
                if turn%2:names.reverse()
                for name in names:
                    if not records[name]["passed"]:continue
                    records[name]["timing"].append(timed(functions[name],warm,repeats))
            for record in records.values():
                record["telemetry_after"]=telemetry()
                print(queries,keys,dim,record["input_layout"],record["backend"],record["passed"],
                      [round(t["event_ms"]["median"],4) for t in record["timing"]],flush=True)
            if native is not None and queries<=1024 and "production_full128" in records:
                original=(inputs,native_out,native_lse)
                binding_bytes=sum(t.numel()*t.element_size() for t in inputs+[native_out,native_lse])
                slots=max(2,(64*1024**2)//binding_bytes+1)
                pool=[]
                for _ in range(slots):
                    clones=[]
                    for t in inputs:
                        clone=torch.empty_strided(t.shape,t.stride(),device="cuda",dtype=t.dtype)
                        clone.copy_(t)
                        clones.append(clone)
                    pool.append((clones,torch.empty_like(native_out),torch.empty_like(native_lse)))
                graphs={}
                for mode in ["warm_l2_graph","cold_l2_graph"]:
                    graph=torch.cuda.CUDAGraph()
                    torch.cuda.synchronize()
                    with torch.cuda.graph(graph):
                        for slot in range(slots):
                            inputs,native_out,native_lse=pool[slot if mode=="cold_l2_graph" else 0]
                            production_dense()
                    timing_graph=timed(graph.replay,3,7)
                    for key in ["event_ms","wall_ms"]:
                        for statistic in ["median","min","max","p10","p90"]:timing_graph[key][statistic]/=slots
                    graphs[mode]=dict(timing=timing_graph,nodes=slots,unique_binding_bytes=binding_bytes*(slots if mode=="cold_l2_graph" else 1))
                inputs,native_out,native_lse=original
                records["production_full128"]["graphs"]=graphs
            targets=[torch.empty_like(t) for t in (q,k,v)]
            def copy():
                for dst,src in zip(targets,inputs):dst.copy_(src if layout==0 else src.transpose(0,1))
            cast_target=torch.empty_like(half,dtype=torch.float32)
            report["results"].append(dict(backend="output_cast_only",input_layout=layout,
                timing=measure(lambda:cast_target.copy_(half),warm,repeats),traffic_bytes=half.numel()*6))
            if layout:
                report["results"].append(dict(backend="copy_only_to_BHLD",input_layout=layout,
                    timing=measure(copy,warm,repeats),traffic_bytes=sum(t.numel()*4 for t in inputs)))
            del targets,cast_target
        del inputs,output,lse,half,fa_lse
        if native is not None:
            native.dense_destroy(handle)
            del workspace,native_out,native_lse
        if cat and dim==128 and heads==kv_heads and not causal:
            del cat_inputs,cat_output
            if cat32:del cat_float,cat_lse
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True)
    parser.add_argument("--lengths",nargs="+",type=int,default=[4096,16384,30801,34457,75626,31222,34878,128,512,1024])
    parser.add_argument("--layouts",nargs="+",type=int,choices=[0,1,2],default=[0,1,2])
    parser.add_argument("--rounds",type=int,default=2)
    parser.add_argument("--validate-only",action="store_true")
    parser.add_argument("--cat",action="store_true")
    parser.add_argument("--cat32",action="store_true")
    parser.add_argument("--only",nargs="+")
    parser.add_argument("--ceilings",action="store_true")
    parser.add_argument("--production",action="store_true")
    args=parser.parse_args()
    if args.rounds<=0 or any(n<=0 for n in args.lengths):parser.error("positive lengths/rounds required")
    sources=snapshot(args.output)
    for _ in range(40):
        util=int(subprocess.check_output(["nvidia-smi","--query-gpu=utilization.gpu","--format=csv,noheader,nounits"],text=True))
        if not util:break
        time.sleep(.5)
    else:raise RuntimeError("GPU busy")
    torch.manual_seed(702026)
    ceiling=None
    if args.ceilings:
        from phase2c_roofline import ceilings
        ceiling=ceilings()
    # Reproduce the four Phase2B.5 RNG-consuming oracle fixtures before its five lengths.
    for qr,kr,h,kh,d in [(17,31,4,2,128),(129,131,2,2,64),(17,31,2,2,72),(17,31,2,2,128)]:
        for shape in [(h,qr,d),(kh,kr,d),(kh,kr,d)]:torch.randn(shape,device="cuda",dtype=torch.float16)
    result=dict(environment=environment(),executed_sources=sources,ceilings=ceiling,seed=702026,rtol_l2=.003,atol=.002,lse_atol=.0001,
        source="peisuke b12f7a8; tlsneo b61a7fb; existing torch 449b176/CUTLASS f88806b",
        scope="isolated external forward + optional cast; LSE enabled; no norm/RoPE/range guard",
        results=[],oracle=[])
    if not args.validate_only:
        order=list(dict.fromkeys([4096,16384,30801,34457,75626]+args.lengths))
        for length in order:
            q,k,v=[torch.randn(56,length,128,device="cuda",dtype=torch.float16) for _ in range(3)]
            if length in args.lengths:
                result["results"].append(case(q,k,v,False,args.layouts,args.rounds,cat=args.cat,cat32=args.cat32,only=args.only,production=args.production))
                save(args.output,result)
            del q,k,v
            torch.cuda.empty_cache()
    for qr,kr,h,kh,d,causal in [(17,31,4,2,128,False),(129,129,2,2,64,True),
            (17,31,2,2,72,False),(128,128,2,1,128,True),
            (17,31,2,2,128,False),(63,65,2,2,128,False),(65,129,2,2,128,False)]:
        q=torch.randn(h,qr,d,device="cuda",dtype=torch.float16)
        k,v=[torch.randn(kh,kr,d,device="cuda",dtype=torch.float16) for _ in range(2)]
        result["oracle"].append(case(q,k,v,causal,args.layouts,args.rounds,not args.validate_only,args.cat,args.cat32,args.only,args.production))
        save(args.output,result)
    if not all(r["passed"] for c in result["results"]+result["oracle"] for r in c["results"] if "passed" in r):
        result["status"]="failed"
        save(args.output,result)
        raise RuntimeError("numeric gate failed; failed candidates excluded")
    result["status"]="passed"
    save(args.output,result)


if __name__=="__main__":
    with torch.inference_mode():main()
