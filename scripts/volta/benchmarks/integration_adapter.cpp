#include "models/h3/dense.h"

#include <memory>
#include <string>

namespace {
thread_local std::string error;
namespace dense = h3::model::dense;
}

extern "C" const char* integration_error() { return error.c_str(); }

extern "C" void* integration_create(int rows, int hidden, int heads, int ffn, int chunk,
    std::size_t workspace, void* const* codes, float* const* scales,
    const __nv_bfloat16* const* biases, const __nv_bfloat16* const* norms, float* h,
    const float* modulation, const std::int32_t* row_mod, const __nv_bfloat16* rope,
    int mods, int policy, cudaStream_t stream) {
  try {
    int device = -1;
    CUDA_CHECK(cudaGetDevice(&device));
    h3::model::Block weights;
    weights.qkv = {codes[0], scales[0], biases[0], 3 * heads * 128, hidden};
    weights.out = {codes[1], scales[1], biases[1], hidden, heads * 128};
    weights.fc1 = {codes[2], scales[2], biases[2], 2 * ffn, hidden};
    weights.fc2 = {codes[3], scales[3], biases[3], hidden, ffn};
    weights.norm1 = norms[0]; weights.norm2 = norms[1]; weights.q_norm = norms[2]; weights.k_norm = norms[3];
    const auto storage = scales[0] ? h3::linear::Format::int8 : h3::linear::Format::bf16;
    const auto backend = h3::gpu::pick_block(h3::gpu::read(device), h3::gpu::compiled_backends(), {.storage = storage});
    const dense::Input input{h, modulation, {nullptr, row_mod, 0, mods, 6 * hidden}, rope, 1, 1, 1};
    return new dense::Block({rows, hidden, heads, ffn, chunk, workspace}, weights, backend,
                             static_cast<h3::kernels::numeric::Policy>(policy), input, device, stream);
  } catch (const std::exception& e) { error = e.what(); return nullptr; }
}

extern "C" void integration_destroy(void* handle) { delete static_cast<dense::Block*>(handle); }
extern "C" std::size_t integration_bytes(void* handle) { return static_cast<dense::Block*>(handle)->allocated_bytes(); }
extern "C" int integration_run(void* handle, int reset, int graph, const cudaEvent_t* events, float* const* values,
                                 const std::size_t* value_bytes) {
  try {
    auto& block = *static_cast<dense::Block*>(handle);
    if (reset) block.reset();
    dense::Trace trace;
    if (events) trace = {events[0], events[1], events[2], events[3], events[4]};
    if (values) {
      if (!value_bytes) throw std::runtime_error("missing trace bounds");
      for (std::size_t i = 0; i < trace.values.size(); ++i) trace.values[i] = {values[i], value_bytes[i]};
    }
    block.run(1, 1, 1, graph != 0, trace);
    return 0;
  } catch (const std::exception& e) { error = e.what(); return 1; }
}

extern "C" int integration_finish(void* handle, unsigned* status) {
  try {
    const auto result = static_cast<dense::Block*>(handle)->finish();
    status[0] = result.linear; status[1] = result.attention; status[2] = result.epilogue; status[3] = result.warnings;
    return result.ok() ? 0 : 2;
  } catch (const std::exception& e) { error = e.what(); return 1; }
}
