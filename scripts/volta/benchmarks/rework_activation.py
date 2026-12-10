#!/usr/bin/env python3
"""Run newly captured public post-norm/RoPE QKV through the real component API."""
import argparse
import ctypes as C
import hashlib
import json
import math
from pathlib import Path

import torch

from candidates import bind, pointer, stream, P, I, Z
from common import environment, measure, save
from compare_gemm import metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples",type=Path,required=True)
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    lib=bind("build-volta-rework/libcomponent.so",[("component_create_f32",[I]*6+[P]*8+[I,P],P),
        ("component_error",[],C.c_char_p),("component_bytes",[P],Z),("component_destroy",[P],None),
        ("component_run",[P,P,Z]+[P]*5,I)])
    out=dict(environment=environment(),scope="external Eros/ComfyUI post Norm/RoPE; head0 first17 queries x all keys; not tela trajectory",
        statistics=[json.loads(line) for line in (args.samples/"statistics.jsonl").read_text().splitlines()],results=[])
    for path in sorted(args.samples.glob("step*-block*.pt")):
        sample=torch.load(path,weights_only=True,map_location="cuda")
        q,k,v=(sample[key] for key in ("q","k","v"))
        queries,keys=q.shape[0],k.shape[0]
        packed=torch.zeros(keys,384,device="cuda")
        packed[:queries,:128]=q[:,0]
        packed[:,128:256]=k[:,0]
        packed[:,256:]=v[:,0]
        y=torch.empty(queries,128,device="cuda")
        lse=torch.empty(queries,device="cuda")
        status=torch.empty(1,device="cuda",dtype=torch.int32)
        handle=lib.component_create_f32(queries,keys,1,1,128,0,*map(pointer,(packed,packed[:,128:],packed[:,256:],y,lse,status)),0,0,0,stream())
        if not handle:raise RuntimeError(lib.component_error().decode())
        try:
            size=lib.component_bytes(handle)
            scratch=torch.empty(size,device="cuda",dtype=torch.uint8)
            def run():
                code=lib.component_run(handle,pointer(scratch),size,stream(),0,0,0,0)
                if code:raise RuntimeError(lib.component_error().decode())
            run()
            admission=int(status.item())
            reference_score=q[:,0].double()@k[:,0].double().T/math.sqrt(128)
            reference=reference_score.softmax(-1)@v[:,0].double()
            half_score=q[:,0].half().double()@k[:,0].half().double().T/math.sqrt(128)
            unguarded=half_score.softmax(-1).half().double()@v[:,0].half().double()
            result=dict(sample=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),queries=queries,keys=keys,
                admission=admission,conversion_loss=bool(admission&16),precision_loss=bool(admission&64),
                poisoned=bool(y.isnan().all()),accepted=admission==0,scratch_bytes=size,
                unguarded_half_diagnostic=metrics(unguarded,reference),
                diagnostic_scope="FP64 half QK and half probabilities; not native output or a threshold justification",
                native_error=metrics(y,reference) if admission==0 else None,
                timing=measure(run,2,5))
            out["results"].append(result);save(args.output,out)
        finally:
            torch.cuda.synchronize();lib.component_destroy(handle)
    out["accepted_samples"]=sum(r["accepted"] for r in out["results"])
    save(args.output,out)


if __name__=="__main__":
    with torch.inference_mode():main()
