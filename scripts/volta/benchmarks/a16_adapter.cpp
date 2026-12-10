#include "kernels/linear/compat/a16.h"

#include <memory>
#include <string>

namespace {
namespace a16 = h3::linear::compat::a16;
thread_local std::string error;
struct Handle {
  a16::Prepared weight;
  a16::Binding binding;
};
}

extern "C" const char* a16_error() { return error.c_str(); }
extern "C" std::size_t a16_weight_bytes(int n, int k) {
  try { return a16::weight_bytes(n, k); }
  catch (const std::exception& e) { error = e.what(); return 0; }
}
extern "C" std::size_t a16_scratch_bytes(int m, int n, int k, int chunk, std::size_t workspace) {
  try { return a16::scratch_bytes({{m, n, k, chunk}, workspace}); }
  catch (const std::exception& e) { error = e.what(); return 0; }
}
extern "C" void* a16_create(void* source, float* scale, const __nv_bfloat16* bias,
    int n, int k, void* memory, std::size_t bytes, cudaStream_t stream) {
  try {
    auto h = std::make_unique<Handle>();
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) throw std::runtime_error("current device unavailable");
    h->binding = {1, 1, device, stream};
    if (scale) {
      h3::linear::Weight w{source, scale, bias, n, k};
      h->weight = a16::prepare(w, h->binding, memory, bytes);
    } else h->weight = a16::prepare(static_cast<const __nv_bfloat16*>(source), bias, n, k, h->binding, memory, bytes);
    return h.release();
  } catch (const std::exception& e) { error = e.what(); return nullptr; }
}
extern "C" void a16_destroy(void* handle) { delete static_cast<Handle*>(handle); }
namespace {
int run(void* handle, const void* x, float* y, unsigned* status, int m, int chunk,
    int bf16, void* scratch, std::size_t bytes, std::size_t workspace, cudaEvent_t weights,
    const h3::linear::compat::ChunkEvents* events, std::size_t count, a16::NumericPolicy policy, unsigned* warnings) {
  try {
    const auto& h = *static_cast<Handle*>(handle);
    const a16::Plan plan{{m, h.weight.n, h.weight.k, chunk}, workspace, false, policy, warnings};
    const h3::linear::compat::Trace trace{weights, {events, count}};
    if (bf16) a16::multiply(plan, h.weight, h.binding, static_cast<const __nv_bfloat16*>(x), y, status, scratch, bytes, trace);
    else a16::multiply(plan, h.weight, h.binding, static_cast<const float*>(x), y, status, scratch, bytes, trace);
    return 0;
  } catch (const std::exception& e) { error = e.what(); return 1; }
}
}

extern "C" int a16_run(void* handle, const void* x, float* y, unsigned* status, int m, int chunk,
    int bf16, void* scratch, std::size_t bytes, std::size_t workspace, cudaEvent_t weights,
    const h3::linear::compat::ChunkEvents* events, std::size_t count) {
  return run(handle, x, y, status, m, chunk, bf16, scratch, bytes, workspace, weights, events, count,
      a16::NumericPolicy::strict, nullptr);
}

extern "C" int a16_run_numeric(void* handle, const void* x, float* y, unsigned* status, int m, int chunk,
    int bf16, void* scratch, std::size_t bytes, std::size_t workspace, cudaEvent_t weights,
    const h3::linear::compat::ChunkEvents* events, std::size_t count, int policy, unsigned* warnings) {
  return run(handle, x, y, status, m, chunk, bf16, scratch, bytes, workspace, weights, events, count,
      static_cast<a16::NumericPolicy>(policy), warnings);
}
