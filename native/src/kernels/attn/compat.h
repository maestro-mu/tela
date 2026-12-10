#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace h3::attn::compat {

template<class T> struct View {
  T* data = nullptr;
  std::int64_t row_stride = 0, head_stride = 0, batch_stride = 0;
};

struct Shape {
  int queries = 0, keys = 0, heads = 0, batches = 1;
  int kv_heads = 0, dim = 0, value_dim = 0;
};

struct Args {
  View<__half> q, k, v;
  View<float> out;
  float* lse = nullptr;
  float scale = 0;
};

struct DensePlan {
  Shape shape;
  std::size_t scratch_bytes = 0;
  int device = -1;
  bool pack_inputs = true, pack_output = true;
};

std::size_t bytes(Shape shape);
DensePlan plan(Shape shape, const Args& layout, int device);
void attend(const DensePlan& plan, const Args& args, void* scratch, std::size_t scratch_bytes, cudaStream_t stream);

}
