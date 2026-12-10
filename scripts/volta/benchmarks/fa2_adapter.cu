#include "flash_fwd_launch_template.h"

#include <cmath>
#include <exception>
#include <string>

namespace {
thread_local std::string error;

template<int Dim, bool Causal>
void launch(FLASH_NAMESPACE::Flash_fwd_params& p, cudaStream_t stream) {
    using Traits = Flash_fwd_kernel_traits<Dim, (Causal && Dim > 64 ? 64 : 128), 64, 4>;
    FLASH_NAMESPACE::run_flash_fwd<Traits, false, Causal>(p, stream);
}

template<bool Causal>
void dispatch(FLASH_NAMESPACE::Flash_fwd_params& p, cudaStream_t stream) {
    if (p.d <= 64) launch<64, Causal>(p, stream);
    else if (p.d <= 96) launch<96, Causal>(p, stream);
    else launch<128, Causal>(p, stream);
}
}

extern "C" const char* fa2_error() { return error.c_str(); }

extern "C" int fa2_run(void* q, void* k, void* v, void* out, void* lse,
                       int queries, int keys, int heads, int kv_heads, int dim,
                       int layout, int causal, cudaStream_t stream) {
    try {
        if (queries <= 0 || keys <= 0 || heads <= 0 || kv_heads <= 0 || heads % kv_heads ||
            dim <= 0 || dim > 128 || dim % 8 || layout < 0 || layout > 2)
            throw std::runtime_error("unsupported isolated FA2 probe shape");
        FLASH_NAMESPACE::Flash_fwd_params p{};
        p.q_ptr=q; p.k_ptr=k; p.v_ptr=v; p.o_ptr=out; p.softmax_lse_ptr=lse;
        const std::int64_t row = std::int64_t(heads+2*kv_heads)*dim;
        p.q_row_stride=layout==2 ? row : (layout ? heads*dim : dim);
        p.k_row_stride=p.v_row_stride=layout==2 ? row : (layout ? kv_heads*dim : dim);
        p.q_head_stride=layout ? dim : std::int64_t(queries)*dim;
        p.k_head_stride=p.v_head_stride=layout ? dim : std::int64_t(keys)*dim;
        p.o_row_stride=std::int64_t(heads)*dim; p.o_head_stride=dim;
        p.q_batch_stride=std::int64_t(queries)*heads*dim;
        p.k_batch_stride=p.v_batch_stride=std::int64_t(keys)*kv_heads*dim;
        p.o_batch_stride=std::int64_t(queries)*heads*dim;
        p.b=1; p.h=heads; p.h_k=kv_heads; p.h_h_k_ratio=heads/kv_heads;
        p.seqlen_q=queries; p.seqlen_k=keys; p.d=dim; p.total_q=queries;
        p.seqlen_q_rounded=(queries+127)/128*128;
        p.seqlen_k_rounded=(keys+127)/128*128; p.d_rounded=(dim+31)/32*32;
        p.scale_softmax=1.f/std::sqrt(float(dim));
        p.scale_softmax_log2=p.scale_softmax*1.4426950408889634f;
        p.p_dropout=1.f; p.p_dropout_in_uint8_t=255; p.rp_dropout=1.f;
        p.scale_softmax_rp_dropout=p.scale_softmax;
        p.window_size_left=-1; p.window_size_right=causal ? 0 : -1;
        p.is_causal=bool(causal); p.is_seqlens_k_cumulative=true;
        p.num_splits=1;
        if (causal) dispatch<true>(p,stream); else dispatch<false>(p,stream);
        return 0;
    } catch (const std::exception& e) { error=e.what(); return 1; }
}
