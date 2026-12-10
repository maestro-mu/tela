#!/usr/bin/env python3
"""Identical seeded full invocations for all numerical policies and long-L shapes."""
import argparse
import ctypes as C
from pathlib import Path
import statistics
from types import SimpleNamespace

import torch

from candidates import bind, pointer
from common import environment, save
from numeric_attention import digest, POLICIES
from phase2c1 import component


def library(path, policy):
    p,i=C.c_void_p,C.c_int
    raw=bind(str(path),[("component_create_numeric_transform_f32",[i]*6+[p]*8+[i,p,i,p],p),
        ("component_error",[],C.c_char_p),("component_bytes",[p],C.c_size_t),
        ("component_destroy",[p],None),("component_run",[p,p,C.c_size_t]+[p]*5,i)])
    warnings=torch.empty(1,device="cuda",dtype=torch.int32)
    def create(*args):
        return raw.component_create_numeric_transform_f32(*args[:-1],pointer(warnings),policy,args[-1])
    return SimpleNamespace(component_create_f32=create,component_error=raw.component_error,
        component_bytes=raw.component_bytes,component_destroy=raw.component_destroy,component_run=raw.component_run,
        warnings=warnings)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build",type=Path,default=Path("build-volta-numeric"))
    parser.add_argument("--lengths",type=int,nargs="+",default=[4096,30801,34457,31222,34878,75626])
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    path=args.build/"libcomponent.so"
    report=dict(environment=environment(),binary_sha256=digest(path),seed_base=702026,seed_rule="702026 + length; reset for every policy/round",
        scope="same previous synthetic BF16-grid FP32 raw/norm/RoPE fixture; all full invocations; two alternating rounds",
        results=[])
    for length in args.lengths:
        record=dict(length=length,policies={},policy_order=[])
        names=list(POLICIES) if len(report["results"])%2==0 else list(reversed(POLICIES))
        for order in (names,list(reversed(names))):
            record["policy_order"].append(order)
            for name in order:
                torch.manual_seed(702026+length)
                lib=library(path,POLICIES[name])
                result=component(length,lib,1)
                result["warnings"]=int(lib.warnings.item())
                if name in record["policies"]:
                    previous=record["policies"][name]
                    if any(previous[k]!=result[k] for k in ("error","head_errors","lse_abs","workspace_bytes","warnings")):
                        raise RuntimeError("same-value policy repetition changed numerical result or plan")
                    previous["timing"].extend(result["timing"])
                    previous["stages_ms"]={k:statistics.median(s[k] for run in previous["timing"] for s in run["samples"])
                        for k in previous["stages_ms"]}
                else:
                    record["policies"][name]=result
                torch.cuda.empty_cache()
                print(length,name,result["stages_ms"],result["workspace_bytes"],flush=True)
        report["results"].append(record)
        save(args.output,report)
    report["passed"]=all(p["passed"] for row in report["results"] for p in row["policies"].values())
    save(args.output,report)
    if not report["passed"]:
        raise RuntimeError("policy invocation numerical gate failed")


if __name__=="__main__":
    with torch.inference_mode():
        main()
