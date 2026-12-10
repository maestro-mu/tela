#include "core/bump.h"
#include "kernels/linear/a16.h"
#include "kernels/attn/volta.h"
#include "kernels/attn/volta_prepare.h"
#include "kernels/norm/f32.h"

#include <exception>
#include <cmath>
#include <string>

namespace {
thread_local std::string error;
struct Snapshot { h3::linear::a16::PreparedWeight weight; };
template<class F> int checked(F fn) {
  try { fn(); return 0; }
  catch (const std::exception& e) { error = e.what(); return 1; }
}
}

extern "C" {
const char* prior_error() { return error.c_str(); }
void* prior_create() {
  try { return new Snapshot; }
  catch (const std::exception& e) { error=e.what(); return nullptr; }
}
void prior_destroy(void* handle) { delete static_cast<Snapshot*>(handle); }
int prior_weight(void* handle, void* codes, float* scale, const __nv_bfloat16* bias,
                 int n, int k, int kind, void* storage, std::size_t bytes, cudaStream_t stream) {
  return checked([&] {
    auto arena = h3::Bump::over(storage, bytes);
    h3::linear::Weight w{.codes=codes,.scale=scale,.bias=bias,.rows=n,.cols=k,
                         .hadamard=kind == 0 ? 256 : 0};
    static_cast<Snapshot*>(handle)->weight = h3::linear::a16::prepare_weight(
        arena, w, kind == 0 ? CUDA_R_8I : CUDA_R_16BF, stream);
  });
}
int prior_run(void* handle, const void* x, float* y, int m, int chunk, int bf16,
              void* scratch, std::size_t bytes, cudaStream_t stream) {
  return checked([&] {
    auto arena = h3::Bump::over(scratch, bytes);
    h3::linear::a16::multiply(arena, static_cast<Snapshot*>(handle)->weight,
        {.x=x,.y=y,.rows=m,.x_type=bf16 ? CUDA_R_16BF : CUDA_R_32F,.chunk_rows=chunk}, stream);
  });
}
int prior_attention(const __half* q, const __half* k, const __half* v, float* out, float* lse,
                    int qrows, int krows, int heads, int kv_heads, int dim, int packed,
                    int causal, int valid_keys, cudaStream_t stream) {
  return checked([&] {
    const auto row_stride=std::int64_t(heads+2*kv_heads)*dim;
    h3::attn::volta::attend({
      .q={q,packed==2 ? row_stride : (packed ? heads*dim : dim),packed ? dim : std::int64_t(qrows)*dim},
      .k={k,packed==2 ? row_stride : (packed ? kv_heads*dim : dim),packed ? dim : std::int64_t(krows)*dim},
      .v={v,packed==2 ? row_stride : (packed ? kv_heads*dim : dim),packed ? dim : std::int64_t(krows)*dim},
      .out={out,packed ? heads*dim : dim,packed ? dim : std::int64_t(qrows)*dim},
      .queries=qrows,.keys=krows,.heads=heads,.kv_heads=kv_heads,.dim=dim,
      .scale=1.f/std::sqrt(float(dim)),.mask={.valid_keys=valid_keys,.causal=bool(causal)},.lse=lse}, stream);
  });
}
int prior_norm(const float* x, const __nv_bfloat16* weight, float* y, int m, int k,
               int center, float eps, cudaStream_t stream) {
  return checked([&] { h3::norm::normalize(
      {.x=x,.out=y,.rows=m,.cols=k,.weight=weight,.eps=eps,.center_mean=bool(center)}, stream); });
}
int prior_prepare(const float* x, __half* q, __half* k, __half* v, float* peak,
                  const __nv_bfloat16* qw, const __nv_bfloat16* kw,
                  int m, int heads, int dim, cudaStream_t stream) {
  return checked([&] { h3::attn::volta::prepare(
      {.qkv=x,.q=q,.k=k,.v=v,.v_peak=peak,.q_norm=qw,.k_norm=kw,
       .rows=m,.heads=heads,.kv_heads=heads,.dim=dim}, stream); });
}
}
