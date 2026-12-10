#!/usr/bin/env python3
"""Cold library/algorithm/allocation boundary, kept separate from steady timings."""
import argparse
import ctypes as C
import hashlib
from pathlib import Path
import time

import torch
from safetensors import safe_open

from common import environment, measure, save
from compare_gemm import inputs
from rework_gemm import Production


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",required=True)
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    torch.manual_seed(702026)
    cudart=C.CDLL("libcudart.so.12")
    runtime,driver=C.c_int(),C.c_int()
    if cudart.cudaRuntimeGetVersion(C.byref(runtime)) or cudart.cudaDriverGetVersion(C.byref(driver)):
        raise RuntimeError("CUDA version query failed")
    lt=C.CDLL("libcublasLt.so.12")
    lt.cublasLtGetVersion.restype=C.c_size_t
    loaded=sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
        if "/" in line and any(name in line for name in ["libcudart.so","libcublasLt.so"])})
    hashes={}
    for path in loaded:
        with Path(path).open("rb") as handle:hashes[path]=hashlib.file_digest(handle,"sha256").hexdigest()
    versions=dict(runtime_api=runtime.value,driver_api=driver.value,lt_api=lt.cublasLtGetVersion(),loaded_sha256=hashes)
    with safe_open(args.model,framework="pt",device="cpu") as model:
        w=model.get_tensor("blocks.0.attn.qkv_proj.weight").cuda()
        scale=model.get_tensor("blocks.0.attn.qkv_proj.weight_scale").flatten().cuda()
    report=dict(environment=environment(),versions=versions,scope="source H2D/context initialized before interval; first native snapshot/scratch/output allocation and Lt call included",results=[])
    for rows in [128,4096]:
        x=inputs(rows,w.shape[1]).bfloat16().float()
        torch.cuda.synchronize()
        free_before,total=torch.cuda.mem_get_info()
        begin=time.perf_counter()
        p=Production(x,w,scale,None,4096)
        torch.cuda.synchronize()
        allocation_prepare_ms=(time.perf_counter()-begin)*1000
        begin=time.perf_counter()
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record();p.run();end.record();end.synchronize()
        first_wall_ms=(time.perf_counter()-begin)*1000
        first_event_ms=start.elapsed_time(end)
        try:
            if p.status.item()!=0:raise RuntimeError("startup input rejected")
            free_after,_=torch.cuda.mem_get_info()
            report["results"].append(dict(m=rows,n=len(w),k=w.shape[1],snapshot_bytes=p.snapshot.numel(),scratch_bytes=p.scratch.numel(),
                allocation_prepare_wall_ms=allocation_prepare_ms,first_projection_wall_ms=first_wall_ms,
                first_projection_event_ms=first_event_ms,warm=measure(p.run,2,5),
                cuda_total_bytes=total,cuda_free_before=free_before,cuda_free_after=free_after,
                torch_allocated_bytes=torch.cuda.memory_allocated(),torch_reserved_bytes=torch.cuda.memory_reserved(),
                library_scope="process Lt cold at M128; fresh M4096 heuristic after M128; not full loader cold-start"))
        finally:torch.cuda.synchronize();p.close();del p
    save(args.output,report)


if __name__=="__main__":
    with torch.inference_mode():main()
