#include "kernels/norm/f32.h"
#include "kernels/norm/find_mod.cuh"
#include "core/check.h"

#include <cmath>

namespace h3::norm::f32 {
namespace {

constexpr int k_threads = 256;

int grid(std::size_t n) { return int(std::min<std::size_t>((n + k_threads - 1) / k_threads, 65535)); }

template<bool Gate>
__global__ void apply(float* __restrict__ x, const float* __restrict__ y, const float* shift,
                      const float* scale, Rows map, int begin, int rows, int cols,
                      unsigned* status) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < std::size_t(rows) * cols; i += std::size_t(gridDim.x) * blockDim.x) {
    const int mod = norm::find_mod(map.ranges, map.count, map.row_mod, begin + int(i / cols));
    if (mod < 0 || mod >= map.mods) { atomicOr(status, 1u); x[i] = NAN; continue; }
    const auto at = std::size_t(mod) * map.stride + i % cols;
    const float result = Gate ? fmaf(y[i], scale[at], x[i]) : fmaf(x[i], 1.f + scale[at], shift[at]);
    if (!isfinite(result)) atomicOr(status, 2u);
    x[i] = result;
  }
}

__global__ void activate(const float* __restrict__ dual, float* __restrict__ out,
                         int rows, int cols, unsigned* status) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < std::size_t(rows) * cols; i += std::size_t(gridDim.x) * blockDim.x) {
    const auto at = (i / cols) * (2 * std::size_t(cols)) + i % cols;
    const float gate = dual[at];
    const float result = (gate / (1.f + expf(-gate))) * dual[at + cols];
    if (!isfinite(result)) atomicOr(status, 2u);
    out[i] = result;
  }
}

__global__ void finite_values(const float* __restrict__ values, std::size_t count, unsigned* status) {
  for (auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += std::size_t(gridDim.x) * blockDim.x)
    if (!isfinite(values[i])) atomicOr(status, 2u);
}

__global__ void merge(unsigned* destination, const unsigned* source) { *destination |= *source; }

void validate(Rows map, int rows, int cols, unsigned* status) {
  if (rows <= 0 || cols <= 0 || !status || map.count < 0 || map.mods <= 0 || map.stride < cols ||
      (map.count && !map.ranges)) throw std::runtime_error("FP32 modulation: invalid bounds");
}

}

void modulate(float* x, const float* shift, const float* scale, Rows map, int begin,
              int rows, int cols, unsigned* status, cudaStream_t stream) {
  validate(map, rows, cols, status);
  if (!x || !shift || !scale || begin < 0) throw std::runtime_error("FP32 modulation: null binding");
  apply<false><<<grid(std::size_t(rows) * cols), k_threads, 0, stream>>>(x, nullptr, shift, scale, map, begin, rows, cols, status);
  CUDA_CHECK(cudaGetLastError());
}

void gate(float* h, const float* y, const float* scale, Rows map, int begin,
          int rows, int cols, unsigned* status, cudaStream_t stream) {
  validate(map, rows, cols, status);
  if (!h || !y || !scale || begin < 0) throw std::runtime_error("FP32 gate: null binding");
  apply<true><<<grid(std::size_t(rows) * cols), k_threads, 0, stream>>>(h, y, nullptr, scale, map, begin, rows, cols, status);
  CUDA_CHECK(cudaGetLastError());
}

void swiglu(const float* dual, float* out, int rows, int cols, unsigned* status, cudaStream_t stream) {
  if (!dual || !out || !status || rows <= 0 || cols <= 0) throw std::runtime_error("FP32 SwiGLU: invalid binding");
  activate<<<grid(std::size_t(rows) * cols), k_threads, 0, stream>>>(dual, out, rows, cols, status);
  CUDA_CHECK(cudaGetLastError());
}

void check_finite(const float* values, std::size_t count, unsigned* status, cudaStream_t stream) {
  if (!values || !count || !status) throw std::runtime_error("FP32 finite scan: invalid binding");
  finite_values<<<grid(count), k_threads, 0, stream>>>(values, count, status);
  CUDA_CHECK(cudaGetLastError());
}

void accumulate(unsigned* destination, const unsigned* source, cudaStream_t stream) {
  merge<<<1, 1, 0, stream>>>(destination, source);
  CUDA_CHECK(cudaGetLastError());
}

}
