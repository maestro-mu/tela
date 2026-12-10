#include "kernels/linear/convrot.cuh"
#include "kernels/common/reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace {
constexpr int threads = 256;
template<class T> __device__ float value(T x) { return float(x); }
template<> __device__ float value(__nv_bfloat16 x) { return __bfloat162float(x); }

template<class T, bool Rotate>
__global__ void prepare(const T* x, __half* y, int* exponent, int rows, int cols) {
  __shared__ float peaks[threads/32];
  __shared__ float rotation[Rotate ? 16*h3::linear::k_convrot_group16_smem_stride : 1];
  const int row = blockIdx.x, tid = threadIdx.x;
  if (row >= rows) return;
  const auto offset = std::size_t(row)*cols;
  float peak = 0.f;
  for (int col=tid; col<cols; col+=threads) {
    const float v = value(x[offset+col]);
    peak = fmaxf(peak, isfinite(v) ? fabsf(v) : CUDART_INF_F);
  }
  peak=h3::kernels::block_reduce_max<threads>(peak,peaks);
  int exp=0;
  if (isfinite(peak)) frexpf(peak,&exp);
  exp=max(exp-11,0);
  if (!tid) exponent[row]=exp;
  const float scale=isfinite(peak) ? ldexpf(1.f,-exp) : CUDART_NAN_F;
  if constexpr (Rotate) {
    const int lane=tid%16, group=tid/16;
    for (int tile=group; tile<cols/256; tile+=16) {
      float v[16];
      const auto at=offset+tile*256+lane*16;
#pragma unroll
      for (int j=0;j<16;++j) v[j]=value(x[at+j])*scale;
      h3::linear::rotate_group16(v,rotation+group*h3::linear::k_convrot_group16_smem_stride,
                                lane,group%2 ? 0xffff0000u : 0x0000ffffu);
#pragma unroll
      for (int j=0;j<16;++j) y[at+j]=__float2half_rn(v[j]);
    }
  } else {
    for (int col=tid;col<cols;col+=threads) y[offset+col]=__float2half_rn(value(x[offset+col])*scale);
  }
}

template<bool Center>
__global__ void normalize(const float* x,const __nv_bfloat16* weight,float* y,int cols,float eps) {
  __shared__ float scratch[threads/32];
  const auto offset=std::size_t(blockIdx.x)*cols;
  float peak=0.f;
  for (int c=threadIdx.x;c<cols;c+=threads) {
    const float v=x[offset+c];
    peak=fmaxf(peak,isfinite(v) ? fabsf(v) : CUDART_INF_F);
  }
  peak=fmaxf(h3::kernels::block_reduce_max<threads>(peak,scratch),sqrtf(eps));
  float mean=0.f;
  if constexpr (Center) {
    const float anchor=x[offset]/peak;
    for (int c=threadIdx.x;c<cols;c+=threads) mean+=x[offset+c]/peak-anchor;
    mean=anchor+h3::kernels::block_reduce_sum<threads>(mean,scratch)/cols;
  }
  float ss=0.f;
  for (int c=threadIdx.x;c<cols;c+=threads) {
    const float z=x[offset+c]/peak-mean;
    ss=fmaf(z,z,ss);
  }
  const float denominator=h3::kernels::block_reduce_sum<threads>(ss,scratch)/cols+(eps/peak)/peak;
  const float inverse=denominator>0.f ? rsqrtf(denominator) : 0.f;
  for (int c=threadIdx.x;c<cols;c+=threads) {
    const float z=(x[offset+c]/peak-mean)*inverse;
    y[offset+c]=isfinite(peak) ? z*(weight ? __bfloat162float(weight[c]) : 1.f) : CUDART_NAN_F;
  }
}

__global__ void decode(const std::int8_t* x,__half* y,std::size_t count) {
  for (auto i=std::size_t(blockIdx.x)*threads+threadIdx.x;i<count;i+=std::size_t(gridDim.x)*threads)
    y[i]=__int2half_rn(x[i]);
}

template<class Out>
__global__ void finish(const float* x,Out* y,const int* xe,const int* we,
                       const float* ws,const __nv_bfloat16* bias,int rows,int cols) {
  const auto count=std::size_t(rows)*cols;
  for (auto i=std::size_t(blockIdx.x)*threads+threadIdx.x;i<count;i+=std::size_t(gridDim.x)*threads) {
    const int row=i/cols,col=i%cols;
    int e=0;
    const float mantissa=ws ? frexpf(ws[col],&e) : 1.f;
    const float z=ldexpf(x[i]*mantissa,xe[row]+(we ? we[col] : 0)+e)+(bias ? __bfloat162float(bias[col]) : 0.f);
    if constexpr (std::is_same_v<Out,__nv_bfloat16>) y[i]=__float2bfloat16_rn(z);
    else y[i]=z;
  }
}
}

extern "C" {
int candidate_norm(const float* x,const __nv_bfloat16* weight,float* y,int rows,int cols,
                    int center,float eps,cudaStream_t stream) {
  if (rows<=0 || cols<=0 || !std::isfinite(eps) || eps<=0.f) return int(cudaErrorInvalidValue);
  if (center) normalize<true><<<rows,threads,0,stream>>>(x,weight,y,cols,eps);
  else normalize<false><<<rows,threads,0,stream>>>(x,weight,y,cols,eps);
  return int(cudaGetLastError());
}
int candidate_prepare(const void* x,__half* y,int* e,int rows,int cols,int bf16,int rotate,cudaStream_t stream) {
  if (rows<=0 || cols<=0 || (rotate && cols%256)) return int(cudaErrorInvalidValue);
  if (bf16) {
    if (rotate) prepare<__nv_bfloat16,true><<<rows,threads,0,stream>>>(static_cast<const __nv_bfloat16*>(x),y,e,rows,cols);
    else prepare<__nv_bfloat16,false><<<rows,threads,0,stream>>>(static_cast<const __nv_bfloat16*>(x),y,e,rows,cols);
  } else {
    if (rotate) prepare<float,true><<<rows,threads,0,stream>>>(static_cast<const float*>(x),y,e,rows,cols);
    else prepare<float,false><<<rows,threads,0,stream>>>(static_cast<const float*>(x),y,e,rows,cols);
  }
  return int(cudaGetLastError());
}
int candidate_weight(const std::int8_t* x,__half* y,std::size_t count,cudaStream_t stream) {
  decode<<<std::min<std::size_t>((count+threads-1)/threads,65535),threads,0,stream>>>(x,y,count);
  return int(cudaGetLastError());
}
int candidate_finish(const float* x,void* y,const int* xe,const int* we,const float* ws,
                      const __nv_bfloat16* bias,int rows,int cols,int bf16,cudaStream_t stream) {
  const auto grid=std::min<std::size_t>((std::size_t(rows)*cols+threads-1)/threads,65535);
  if (bf16) finish<<<grid,threads,0,stream>>>(x,static_cast<__nv_bfloat16*>(y),xe,we,ws,bias,rows,cols);
  else finish<<<grid,threads,0,stream>>>(x,static_cast<float*>(y),xe,we,ws,bias,rows,cols);
  return int(cudaGetLastError());
}
}
