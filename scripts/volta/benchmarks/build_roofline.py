#!/usr/bin/env python3
"""Compile the canonical ceiling functions directly from the repository source."""
import hashlib
from pathlib import Path
import subprocess

source=Path("native/tests/l0/kernels_roofline.cu").read_text()
def between(begin,end):return source[source.index(begin):source.index(end)]
header='''#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublasLt.h>
#include <cstdint>
#include <cstdio>
#include <string>
#include <stdexcept>
#define CUDA_CHECK(call) do { auto status=(call); if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status)); } while(0)
'''
body=between("struct Event {","__global__ void fill_pattern_u32_kernel")
body+=between("__global__ void __launch_bounds__(256)","struct Ceilings {")
body+=between("struct LtShapeResult {","Ceilings measure_ceilings(")
exports='''
extern "C" int roof_memory(float4* src,float4* dst,float* sink,std::size_t bytes,int mode,int grid,cudaStream_t stream) {
  if(mode==0) stream_read_f4_kernel<<<grid,256,0,stream>>>(src,bytes/16,sink);
  else if(mode==1) stream_copy_f4_kernel<<<grid,256,0,stream>>>(src,dst,bytes/16);
  else return int(cudaMemcpyAsync(dst,src,bytes,cudaMemcpyDeviceToDevice,stream));
  return int(cudaGetLastError());
}
extern "C" int roof_tc(void* a,void* b,void* c,void* workspace,int m,int n,int k,cudaStream_t stream,double* results) {
  try {
    cublasLtHandle_t handle=nullptr;
    if(cublasLtCreate(&handle)!=CUBLAS_STATUS_SUCCESS)return 1;
    auto r=bench_cublaslt_best16(handle,workspace,32ull<<20,a,b,c,stream,"FP16_FP32",m,n,k,
      CUDA_R_16F,CUDA_R_32F,CUBLAS_COMPUTE_32F,CUDA_R_32F);
    auto status=cublasLtDestroy(handle);
    results[0]=r.best_us;results[1]=r.best_tflops;results[2]=r.tested_algos;results[3]=r.best_algo_idx;
    return status==CUBLAS_STATUS_SUCCESS && r.tested_algos>0 ? 0 : 1;
  } catch(...) { return 1; }
}
'''
root=Path("build-volta-phase2c")
root.mkdir(exist_ok=True)
generated=root/"roofline.cu"
generated.write_text(header+body+exports)
(root/"roofline-source.sha256").write_text(hashlib.sha256(source.encode()).hexdigest()+"\n")
subprocess.run(["nvcc","-std=c++20","-O3","-arch=sm_70","-Wno-deprecated-gpu-targets",
    "-Xcompiler=-fPIC","--shared","-Xptxas=-v",str(generated),"-lcublasLt",
    "-o",str(root/"libroofline.so")],check=True)
