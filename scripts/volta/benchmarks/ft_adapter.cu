#include "src/fastertransformer/kernels/cutlass_kernels/fpA_intB_gemm/fpA_intB_gemm_template.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include <algorithm>
#include <cstdint>

__global__ void pack_weight(const std::int8_t* source, std::uint8_t* packed, int n, int k) {
 for (auto at=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;at<std::size_t(n)*k;at+=std::size_t(gridDim.x)*blockDim.x) {
  const auto low=at%4;
  const auto logical=at-low+(low==1 ? 2 : low==2 ? 1 : low);
  packed[at]=std::uint8_t(int(source[(logical%n)*k+logical/n])+128);
 }
}
extern "C" int ft_pack(const std::int8_t* source,std::uint8_t* packed,int n,int k,cudaStream_t stream) {
 if(n<=0 || k<=0 || n%4) return int(cudaErrorInvalidValue);
 pack_weight<<<std::min<std::size_t>((std::size_t(n)*k+255)/256,65535),256,0,stream>>>(source,packed,n,k);
 return int(cudaGetLastError());
}
using H=cutlass::half_t;
using Base=typename cutlass::gemm::kernel::DefaultGemm<H,cutlass::layout::RowMajor,8,uint8_t,cutlass::layout::RowMajor,8,float,cutlass::layout::RowMajor,float,cutlass::arch::OpClassTensorOp,cutlass::arch::Sm70,cutlass::gemm::GemmShape<64,128,64>,cutlass::gemm::GemmShape<64,32,64>,cutlass::gemm::GemmShape<8,8,4>,cutlass::epilogue::thread::LinearCombination<float,4,float,float>,cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,2,true,cutlass::arch::OpMultiplyAdd>::GemmKernel;
using Kernel=cutlass::gemm::kernel::GemmFpAIntB<Base::Mma,Base::Epilogue,Base::ThreadblockSwizzle,cutlass::arch::Sm70,Base::kSplitKSerial>;
using Gemm=cutlass::gemm::device::GemmUniversalBase<Kernel>;
extern "C" int probe_fp32(H* a,uint8_t* b,H* scale,float* out,int m,int n,int k,void* ws,cudaStream_t stream) {
 Gemm::Arguments args({m,n,k},{a,k},{b,n},{scale,0},{nullptr,n},{out,n},1,{1.f,0.f});
 Gemm gemm;
 auto st=gemm.can_implement(args);
 if(st!=cutlass::Status::kSuccess) return int(st);
 st=gemm.initialize(args,ws,stream);
 if(st!=cutlass::Status::kSuccess) return int(st);
 return int(gemm.run(stream));
}
