#pragma once

#include "kernels/linear/linear.h"

#include <cstddef>
#include <span>

namespace h3::linear::compat {

inline constexpr std::size_t workspace_bytes = 32 * 1024 * 1024;

struct Shape {
  int m = 0, n = 0, k = 0;
  int chunk_rows = 2048;
};

struct Bf16 {
  const __nv_bfloat16* x = nullptr;
  const __nv_bfloat16* w = nullptr;
  const __nv_bfloat16* bias = nullptr;
  __nv_bfloat16* y = nullptr;
};

struct ChunkEvents {
  cudaEvent_t input = nullptr, product = nullptr, output = nullptr;
};

struct Trace {
  cudaEvent_t weights = nullptr;
  std::span<const ChunkEvents> chunks;
};

std::size_t bf16_bytes(Shape shape);
std::size_t int8_bytes(Shape shape);
void bf16(Shape shape, const Bf16& args, void* scratch, std::size_t bytes, cudaStream_t stream, Trace trace = {});
void int8(Shape shape, const Coded& x, const Weight& w, __nv_bfloat16* y,
          void* scratch, std::size_t bytes, cudaStream_t stream, std::int64_t* dots = nullptr, Trace trace = {});

void widen(const __nv_bfloat16* x, float* y, std::size_t count, cudaStream_t stream);
void round(const float* x, __nv_bfloat16* y, std::size_t count, cudaStream_t stream);

}
