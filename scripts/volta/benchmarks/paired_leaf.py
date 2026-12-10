#!/usr/bin/env python3
"""Repeat old/new leaf with identical input, scratch, output and LSE bindings."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

import torch

from candidates import pointer, stream
from common import environment, save
from compare_attention import lse_contract
from compare_phase2c import error, finite_all, oracle, timed
from phase2c1 import dense_library


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length",type=int,default=75626)
    parser.add_argument("--rounds",type=int,default=4)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.length<=0 or args.rounds<4:parser.error("positive length and at least four rounds required")
    torch.manual_seed(702026)
    data=torch.randn(args.length,3,56,128,device="cuda",dtype=torch.float16)
    inputs=[data[:,i] for i in range(3)]
    rows,ref,logref=oracle(*(t.transpose(0,1) for t in inputs),False)
    output=torch.empty(args.length,56,128,device="cuda")
    lse=torch.empty(56,args.length,device="cuda")
    paths={"phase2c":Path("build-volta-phase2c/libdense.so"),"phase2c1":Path("build-volta-component/libdense.so")}
    libs={name:dense_library(path) for name,path in paths.items()}
    handles={name:lib.dense_create(args.length,args.length,56,2) for name,lib in libs.items()}
    report=dict(environment=environment(),seed=702026,length=args.length,rounds=args.rounds,
        same_input_scratch_output_lse_bindings=True,scope="eager stream; shared fixed addresses; no Cold-L2 Graph claim",
        output_dtype="FP32",lse="FP32 natural logarithm",layout="QKV-strided -> BLHD",sampled_rows=rows,
        full_k=True,heads=56,dim=128,binary_sha256={name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in paths.items()},
        results={name:dict(timing=[]) for name in libs},source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [Path(__file__),Path("scripts/volta/benchmarks/phase2c1.py"),Path("scripts/volta/benchmarks/common.py"),
                Path("native/src/kernels/attn/compat.cu"),Path("native/src/kernels/attn/compat/kernel.cuh")]})
    snapshots={}
    try:
        for name,handle in handles.items():
            if not handle:raise RuntimeError(libs[name].dense_error().decode())
        sizes={name:lib.dense_bytes(handles[name]) for name,lib in libs.items()}
        if len(set(sizes.values()))!=1:raise RuntimeError("legacy/new workspace contract changed")
        size=next(iter(sizes.values()))
        scratch=torch.empty(max(size,1),device="cuda",dtype=torch.uint8)
        functions={}
        for name,lib in libs.items():
            def execute(lib=lib,handle=handles[name]):
                code=lib.dense_run(handle,*map(pointer,inputs),pointer(output),pointer(lse),pointer(scratch),size,stream())
                if code:raise RuntimeError(lib.dense_error().decode())
            functions[name]=execute
            execute()
            metric=error(output[rows].transpose(0,1),ref)
            log=lse_contract(lse[:,rows],logref)
            finite=finite_all(output) and finite_all(lse)
            passed=finite and metric["max_abs"]<.002 and metric["relative_l2"]<.003 and log["lse_passed"]
            report["results"][name].update(passed=bool(passed),finite_all=finite,error=metric,**log)
            snapshots[name]=(output.clone(),lse.clone())
        report["bit_exact"]=all(torch.equal(a,b) for a,b in zip(snapshots["phase2c"],snapshots["phase2c1"]))
        del snapshots
        for turn in range(args.rounds):
            names=list(libs)
            if turn%2:names.reverse()
            for name in names:report["results"][name]["timing"].append(timed(functions[name],1,3))
            save(args.output,report)
        for result in report["results"].values():
            result["median_ms"]=statistics.median(run["event_ms"]["median"] for run in result["timing"])
        report["new_over_old"]=report["results"]["phase2c1"]["median_ms"]/report["results"]["phase2c"]["median_ms"]
        report["status"]="passed" if report["bit_exact"] and all(r["passed"] for r in report["results"].values()) else "failed"
        save(args.output,report)
        if report["status"]!="passed":raise RuntimeError("paired numeric gate failed")
        print(json.dumps({k:report[k] for k in ["length","new_over_old","bit_exact","status"]}),flush=True)
    finally:
        for name,handle in handles.items():
            if handle:libs[name].dense_destroy(handle)


if __name__=="__main__":
    with torch.inference_mode():main()
