#!/usr/bin/env python3
"""Record the actual loaded CUDA libraries and isolated comparison build inputs."""
import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent/"benchmarks"))
import torch
from native import library


def digest(path):
    with path.open("rb") as handle:return hashlib.file_digest(handle,"sha256").hexdigest()


def command(*args):
    return subprocess.check_output(args,text=True).strip()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    prior=args.prior_root.resolve()
    sha=command("git","-C",str(prior),"rev-parse","HEAD")
    if sha!="b61a7fbb425650accaa0a1021a055ed4b0e5dd17":raise ValueError("unexpected prior revision")
    subprocess.run(["git","-C",str(prior),"diff","--exit-code","HEAD","--"],check=True,capture_output=True)
    torch.cuda.init()
    lib=library("build-volta-probe/libprobe.so")
    facts=(C.c_int*8)();device=torch.empty(1,device="cuda",dtype=torch.int32)
    if lib.volta_foundation(device.data_ptr(),facts):raise RuntimeError(lib.volta_error().decode())
    names=["vmm","smem_default_bytes","smem_optin_bytes","vmm_granularity_bytes","cublaslt_version",
           "runtime_version","compiled_cudart_version","driver_api_version"]
    libs=[Path("build-volta-prior")/name for name in ["libcandidate.so","libprior.so","libbaseline.so"]]
    libs += [Path("build-volta-probe/libprobe.so"),prior/"build/libh3_kernels.a",Path("build-volta/libh3_volta.a")]
    kernels=["linear/a16.cu","linear/a16.h","linear/blas.cpp","attn/volta.cu","attn/volta.h",
             "attn/volta_prepare.cu","norm/f32.cu"]
    adapters=[Path("scripts/volta/benchmarks")/name for name in ["prior_adapter.cpp","baseline_adapter.cpp"]]
    auxiliary=[Path("scripts/volta")/name for name in ["measure_output_conversion.py","validate_candidates.py","measure_inventory.py"]]
    loaded=sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                   if any(name in line for name in ["/libcublasLt.so","/libcudart.so"])})
    result=dict(prior_sha=sha,prior_tracked_source_unchanged=True,compiler=command("g++-14","--version").splitlines()[0],
        nvcc=command("nvcc","--version"),library_sha256={str(p):digest(p) for p in libs},
        prior_kernel_sha256={name:digest(prior/"native/src/kernels"/name) for name in kernels},
        adapter_sha256={str(p):digest(p) for p in adapters},build_log_sha256=digest(Path("build-volta-prior/build.log")),
        loaded_probe_facts=dict(zip(names,facts)),loaded_cuda_libraries=loaded,
        additional_source_sha256={str(p):digest(p) for p in auxiliary})
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":main()
