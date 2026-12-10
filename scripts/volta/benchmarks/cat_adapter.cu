#include <cutlass/gemm/device/default_gemm_configuration.h>
#include <cutlass/gemm/kernel/default_gemm.h>
#include "default_fmha.h"

#include <cmath>

template<int Keys>
using Kernel = typename cutlass::gemm::kernel::H3FMHA<cutlass::half_t,
    cutlass::arch::Sm70, true, 64, Keys, 128>::FMHAKernel;

template<int Keys>
struct FloatMma : Kernel<Keys>::MM1 {
    using ThreadMap = typename Kernel<Keys>::MM1::DefaultEpilogue::OutputTileIterator::ThreadMap;
    using OutputTileIterator = cutlass::epilogue::threadblock::PredicatedTileIterator<ThreadMap,float>;
};

template<int Keys>
using FloatKernel = cutlass::gemm::kernel::H3FMHAKernel<typename Kernel<Keys>::MM0,
    FloatMma<Keys>,cutlass::half_t,float,float,float,true,cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly>;

template<int Keys>
__global__ __launch_bounds__(128, 1) void cat_float(typename FloatKernel<Keys>::DirectParams p,float* lse) {
    extern __shared__ __align__(16) unsigned char storage[];
    auto& shared=*reinterpret_cast<typename FloatKernel<Keys>::SharedStorage*>(storage);
    FloatKernel<Keys> kernel;
    kernel(p,shared);
    int row=int(blockIdx.x)*64+int(threadIdx.x);
    if(threadIdx.x<64 && row<p.queries)
        lse[std::int64_t(blockIdx.y)*p.queries+row]=shared.mi[threadIdx.x]*0.6931471805599453f+logf(shared.s_prime[threadIdx.x]);
}

template<int Keys>
__global__ __launch_bounds__(128, 1) void cat_forward(typename Kernel<Keys>::DirectParams p) {
    extern __shared__ __align__(16) unsigned char storage[];
    Kernel<Keys> kernel;
    kernel(p,*reinterpret_cast<typename Kernel<Keys>::SharedStorage*>(storage));
}

template<int Keys>
int launch(void* q,void* k,void* v,void* out,int queries,int keys,int heads,cudaStream_t stream) {
    using Half=cutlass::half_t;
    typename Kernel<Keys>::DirectParams p{static_cast<Half*>(q),static_cast<Half*>(k),
        static_cast<Half*>(v),static_cast<Half*>(out),queries,keys,heads,1.f/std::sqrt(128.f)};
    if constexpr(Keys==128) {
        auto status=cudaFuncSetAttribute(cat_forward<Keys>,cudaFuncAttributePreferredSharedMemoryCarveout,100);
        if(status!=cudaSuccess)return int(status);
    }
    cat_forward<Keys><<<dim3((queries+63)/64,heads),Kernel<Keys>::kThreadCount,
        sizeof(typename Kernel<Keys>::SharedStorage),stream>>>(p);
    return int(cudaGetLastError());
}

extern "C" int cat_run(void* q,void* k,void* v,void* out,
                       int queries,int keys,int heads,int tile,cudaStream_t stream) {
    if(queries<=0||keys<=0||heads<=0||heads>65535||(tile!=64&&tile!=128))
        return int(cudaErrorInvalidValue);
    return tile==128 ? launch<128>(q,k,v,out,queries,keys,heads,stream)
                     : launch<64>(q,k,v,out,queries,keys,heads,stream);
}

extern "C" int cat_run32(void* q,void* k,void* v,float* out,float* lse,
                         int queries,int keys,int heads,cudaStream_t stream) {
    using Half=cutlass::half_t;
    typename FloatKernel<128>::DirectParams p{static_cast<Half*>(q),static_cast<Half*>(k),
        static_cast<Half*>(v),out,queries,keys,heads,1.f/std::sqrt(128.f)};
    auto status=cudaFuncSetAttribute(cat_float<128>,cudaFuncAttributePreferredSharedMemoryCarveout,100);
    if(status!=cudaSuccess)return int(status);
    cat_float<128><<<dim3((queries+63)/64,heads),128,sizeof(typename FloatKernel<128>::SharedStorage),stream>>>(p,lse);
    return int(cudaGetLastError());
}
