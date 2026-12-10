#!/usr/bin/env python3
"""Production W8A16 oracles on all public DiT matrix samples and natural synthetic rows."""
import argparse
import hashlib

import torch
from safetensors import safe_open

from common import environment, save
from compare_gemm import STEMS, inputs, metrics, references, rotation
from rework_gemm import Production


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",required=True)
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    torch.manual_seed(702026)
    r=rotation()
    with open(args.model,"rb") as handle: digest=hashlib.file_digest(handle,"sha256").hexdigest()
    if digest!="9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779":raise ValueError("fixed Ref2VA")
    out=dict(environment=environment(),model_sha256=digest,matrices=[],natural=[])
    with safe_open(args.model,framework="pt",device="cpu") as model:
        for block in range(50):
            for name,stem in STEMS.items():
                key=f"blocks.{block}.{stem}"
                w=model.get_tensor(key+".weight").cuda()
                scale=model.get_tensor(key+".weight_scale").flatten().cuda()
                bias=model.get_tensor(key+".bias").cuda() if key+".bias" in model.keys() else None
                for natural in ([False,True] if block==0 else [False]):
                    x=inputs(8 if not natural else 128,w.shape[1])
                    if not natural:x=x.bfloat16().float()
                    p=Production(x,w,scale,bias,7,0)
                    try:
                        p.run()
                        columns=torch.linspace(0,len(w)-1,8,device="cuda").long()
                        ref,old,identity=references(x,w,scale,bias,list(range(len(x))),columns,r)
                        err=metrics(p.y[:,columns],ref)
                        record=dict(block=block,name=name,m=len(x),n=len(w),k=w.shape[1],full_k=True,
                            samples=len(x)*8,status=int(p.status.item()),error=err,
                            weight_only_vs_fp64_w8a8=metrics(old,ref),original_rotated_max_abs=identity,
                            passed=err["finite"] and err["relative_l2"]<.002 and int(p.status.item())==0)
                        out["natural" if natural else "matrices"].append(record)
                    finally:torch.cuda.synchronize();p.close()
                del x,w,scale,bias,p
            save(args.output,out)
    out["matrix_count"]=len(out["matrices"])
    out["passed"]=out["matrix_count"]==200 and all(r["passed"] for r in out["matrices"])
    save(args.output,out)


if __name__=="__main__":
    with torch.inference_mode():main()
