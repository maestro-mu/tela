#include "kernels/attn/compat.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <string>

namespace {
namespace dense = h3::attn::compat;
thread_local std::string error;

void* create(int queries, int keys, int heads, int kv_heads, int dim, int causal,
    const float* q, const float* k, const float* v, float* out, float* lse, unsigned* admission,
    dense::Norm norm, dense::Rope rope, cudaStream_t stream, bool reuse_q = true) {
  try {
    if (queries <= 0 || keys <= 0 || heads <= 0 || kv_heads <= 0 || dim <= 0 ||
        std::int64_t(heads) + 2LL * kv_heads > std::numeric_limits<int>::max() / dim)
      throw std::runtime_error("invalid benchmark shape");
    const auto rows = std::max(queries, keys);
    const int row_stride = (heads + 2 * kv_heads) * dim;
    dense::Transform transform{norm, rope};
    dense::Raw<float> raw{{q, row_stride, dim, std::int64_t(rows) * row_stride},
        {k, row_stride, dim, std::int64_t(rows) * row_stride}, {v, row_stride, dim, std::int64_t(rows) * row_stride},
        transform, transform};
    dense::Request request;
    request.input = raw;
    request.output = dense::View<float>{out, heads * dim, dim, std::int64_t(queries) * heads * dim};
    request.lse = lse;
    request.admission = admission;
    request.scale = 1.f / std::sqrt(float(dim));
    request.causal = causal != 0;
    request.reuse_staged_q = reuse_q;
    return new dense::Component(dense::plan({queries, keys, heads, 1, kv_heads, dim, dim}, request, 0, stream));
  } catch (const std::exception& e) { error = e.what(); return nullptr; }
}
}

extern "C" const char* component_error() { return error.c_str(); }

extern "C" void* component_create_f32(int queries, int keys, int heads, int kv_heads, int dim, int causal,
    const float* q, const float* k, const float* v, float* out, float* lse, unsigned* admission,
    const __nv_bfloat16* norm, const __nv_bfloat16* rope, int pairs, cudaStream_t stream) {
  dense::Rope table;
  if (rope) table = dense::MatrixRope{rope, pairs, 4LL * pairs, std::int64_t(std::max(queries, keys)) * 4 * pairs};
  return create(queries, keys, heads, kv_heads, dim, causal, q, k, v, out, lse, admission,
      {norm ? 1e-5f : 0.f, norm}, table, stream);
}

extern "C" void* component_create_split_f32(int queries, int keys, int heads, int kv_heads, int dim, int causal,
    const float* q, const float* k, const float* v, float* out, float* lse, unsigned* admission,
    const __nv_bfloat16* norm, const float2* rope, int pairs, float epsilon, cudaStream_t stream) {
  dense::Rope table;
  if (rope) table = dense::SplitRope{rope, pairs, pairs, std::int64_t(std::max(queries, keys)) * pairs};
  return create(queries, keys, heads, kv_heads, dim, causal, q, k, v, out, lse, admission,
      {epsilon, norm}, table, stream);
}

extern "C" void* component_create_policy_f32(int queries, int keys, int heads, int kv_heads, int dim, int causal,
    const float* q, const float* k, const float* v, float* out, float* lse, unsigned* admission,
    const __nv_bfloat16* norm, const __nv_bfloat16* rope, int pairs, int reuse_q, cudaStream_t stream) {
  dense::Rope table;
  if (rope) table = dense::MatrixRope{rope, pairs, 4LL * pairs, std::int64_t(std::max(queries, keys)) * 4 * pairs};
  return create(queries, keys, heads, kv_heads, dim, causal, q, k, v, out, lse, admission,
      {norm ? 1e-5f : 0.f, norm}, table, stream, reuse_q != 0);
}

extern "C" std::size_t component_bytes(void* handle) { return static_cast<dense::Component*>(handle)->scratch_bytes(); }
extern "C" void component_destroy(void* handle) { delete static_cast<dense::Component*>(handle); }

extern "C" int component_run(void* handle, void* scratch, std::size_t bytes, cudaStream_t stream,
    cudaEvent_t transformed, cudaEvent_t prepared, cudaEvent_t attended, cudaEvent_t finished) {
  try {
    dense::attend(*static_cast<dense::Component*>(handle), scratch, bytes, stream, {transformed, prepared, attended, finished});
    return 0;
  } catch (const std::exception& e) { error = e.what(); return 1; }
}
