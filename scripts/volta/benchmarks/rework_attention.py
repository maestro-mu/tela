#!/usr/bin/env python3
"""Staged-Q lifetime A/B with identical seeded values and unchanged admission."""
import argparse
import ctypes as C
import hashlib
from pathlib import Path
from types import SimpleNamespace

import torch

from candidates import bind
from common import environment, save
from phase2c1 import component


def library(path,reuse=None):
    p,i=C.c_void_p,C.c_int
    declarations=[("component_create_f32",[i]*6+[p]*8+[i,p],p),
        ("component_error",[],C.c_char_p),("component_bytes",[p],C.c_size_t),
        ("component_destroy",[p],None),("component_run",[p,p,C.c_size_t]+[p]*5,i)]
    if reuse is not None:declarations.append(("component_create_policy_f32",[i]*6+[p]*8+[i,i,p],p))
    raw=bind(str(path),declarations)
    if reuse is None:return raw
    creator=raw.component_create_policy_f32
    def create(*args):return creator(*args[:-1],int(reuse),args[-1])
    return SimpleNamespace(component_create_f32=create,component_error=raw.component_error,
        component_bytes=raw.component_bytes,component_destroy=raw.component_destroy,component_run=raw.component_run)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True)
    parser.add_argument("--lengths",nargs="+",type=int,default=[128,4096,30801,34457,31222,34878,75626])
    parser.add_argument("--same-build",action="store_true")
    args=parser.parse_args()
    paths={"before":Path("build-volta-component/libcomponent.so"),"after":Path("build-volta-rework/libcomponent.so")}
    if args.same_build:paths["before"]=paths["after"]
    libs={name:library(path,name=="after" if args.same_build else None) for name,path in paths.items()}
    out=dict(environment=environment(),policies="same production binary, explicit lifetime plan" if args.same_build else "approved old binary versus reuse prototype",
        libraries={name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in paths.items()},results=[])
    for length in args.lengths:
        case=dict(length=length,rounds=[])
        for turn in range(2):
            results={}
            for name in (["before","after"] if turn==0 else ["after","before"]):
                torch.manual_seed(702026+length)
                results[name]=component(length,libs[name],2)
                torch.cuda.empty_cache()
            delta=results["before"]["workspace_bytes"]-results["after"]["workspace_bytes"]
            if delta!=4*length*56*128:raise RuntimeError("wrong live-set reduction")
            if results["before"]["error"]!=results["after"]["error"]:raise RuntimeError("numerical A/B mismatch")
            case["rounds"].append(results)
        case["saved_bytes"]=delta
        case["passed"]=all(row[name]["passed"] for row in case["rounds"] for name in libs)
        out["results"].append(case);save(args.output,out)
        print(length,delta,case["passed"],flush=True)
    out["passed"]=all(row["passed"] for row in out["results"])
    save(args.output,out)


if __name__=="__main__":
    with torch.inference_mode():main()
