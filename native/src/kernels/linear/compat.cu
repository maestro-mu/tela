#include "kernels/linear/compat/layout.h"

#include "core/check.h"
#include "core/perf.h"
#include "kernels/linear/blas.h"

#include <initializer_list>
#include <string>

namespace h3::linear::compat {
namespace {

constexpr int block = 256;

struct Region {
  const void* pointer;
  std::size_t bytes;
};

std::uintptr_t end(Region r) {
  const auto begin = reinterpret_cast<std::uintptr_t>(r.pointer);
  if (!r.pointer || r.bytes > std::numeric_limits<std::uintptr_t>::max() - begin)
    throw std::runtime_error("compat: null pointer or address overflow");
  return begin + r.bytes;
}

void disjoint(Region a, Region b) {
  end(a);
  end(b);
  if (overlaps(a.pointer, a.bytes, b.pointer, b.bytes))
    throw std::runtime_error("compat: overlapping output, input or scratch");
}

void buffers(Region output, Region scratch, std::initializer_list<Region> inputs) {
  end(output);
  end(scratch);
  if (reinterpret_cast<std::uintptr_t>(scratch.pointer) % 256)
    throw std::runtime_error("compat: scratch must be 256-byte aligned");
  if (reinterpret_cast<std::uintptr_t>(output.pointer) % 2)
    throw std::runtime_error("compat: output must be BF16 aligned");
  disjoint(output, scratch);
  for (Region input : inputs) {
    if (!input.bytes) continue;
    end(input);
    disjoint(output, input);
    disjoint(scratch, input);
  }
}

int grid(std::size_t count) { return int(std::min<std::size_t>((count + block - 1) / block, 65535)); }

void validate_trace(Trace trace, Shape s) {
  if (!trace.weights && trace.chunks.empty()) return;
  if (!trace.weights || trace.chunks.size() != std::size_t(1 + (s.m - 1) / s.chunk_rows))
    throw std::runtime_error("compat: trace must contain one event triplet per chunk");
  for (const auto& chunk : trace.chunks)
    if (!chunk.input || !chunk.product || !chunk.output) throw std::runtime_error("compat: null trace event");
}

void record(cudaEvent_t event, cudaStream_t stream) {
  if (event) CUDA_CHECK(cudaEventRecord(event, stream));
}

template <class In, class Out>
__global__ void convert_kernel(const In* __restrict__ x, Out* __restrict__ y, std::size_t count) {
  for (std::size_t i = std::size_t(blockIdx.x) * block + threadIdx.x; i < count;
       i += std::size_t(gridDim.x) * block) {
    if constexpr (std::is_same_v<In, __nv_bfloat16>) y[i] = __bfloat162float(x[i]);
    else if constexpr (std::is_same_v<Out, __nv_bfloat16>) y[i] = __float2bfloat16_rn(x[i]);
    else y[i] = __int2half_rn(int(x[i]));
  }
}

template <class In, class Out>
void convert(const In* x, Out* y, std::size_t count, cudaStream_t stream) {
  if (!count || count > std::numeric_limits<std::size_t>::max() / std::max(sizeof(In), sizeof(Out)))
    throw std::runtime_error("compat conversion: invalid count");
  if (reinterpret_cast<std::uintptr_t>(x) % alignof(In) || reinterpret_cast<std::uintptr_t>(y) % alignof(Out))
    throw std::runtime_error("compat conversion: misaligned input/output");
  disjoint({x, count * sizeof(In)}, {y, count * sizeof(Out)});
  convert_kernel<<<grid(count), block, 0, stream>>>(x, y, count);
  CUDA_CHECK(cudaGetLastError());
}

__global__ void sum_kernel(const float* __restrict__ partial, std::int64_t* __restrict__ sum,
                           std::size_t count, bool first) {
  for (std::size_t i = std::size_t(blockIdx.x) * block + threadIdx.x; i < count;
       i += std::size_t(gridDim.x) * block) {
    const std::int64_t value = __float2ll_rn(partial[i]);
    sum[i] = first ? value : sum[i] + value;
  }
}

template <class T>
__global__ void finish_kernel(const T* __restrict__ values, const float* __restrict__ xs,
                              const float* __restrict__ ws, const __nv_bfloat16* __restrict__ bias,
                              __nv_bfloat16* __restrict__ y, std::size_t count, int n) {
  for (std::size_t i = std::size_t(blockIdx.x) * block + threadIdx.x; i < count;
       i += std::size_t(gridDim.x) * block) {
    float value = float(values[i]);
    if constexpr (std::is_same_v<T, std::int64_t>) value = __fmul_rn(__fmul_rn(value, xs[i / n]), ws[i % n]);
    if (bias) value = __fadd_rn(value, __bfloat162float(bias[i % n]));
    y[i] = __float2bfloat16_rn(value);
  }
}

}

void widen(const __nv_bfloat16* x, float* y, std::size_t count, cudaStream_t stream) {
  convert(x, y, count, stream);
}

void round(const float* x, __nv_bfloat16* y, std::size_t count, cudaStream_t stream) {
  convert(x, y, count, stream);
}

void bf16(Shape s, const Bf16& a, void* scratch, std::size_t bytes, cudaStream_t stream, Trace trace) {
  const auto required = bf16_bytes(s);
  validate_trace(trace, s);
  if (bytes < required) throw std::runtime_error("compat BF16: insufficient scratch");
  buffers({a.y, std::size_t(s.m) * s.n * 2}, {scratch, required},
          {{a.x, std::size_t(s.m) * s.k * 2}, {a.w, std::size_t(s.n) * s.k * 2},
           {a.bias, a.bias ? std::size_t(s.n) * 2 : 0}});
  for (const auto* p : {a.x, a.w, a.bias})
    if (reinterpret_cast<std::uintptr_t>(p) % 2) throw std::runtime_error("compat BF16: misaligned input");
  auto bump = Bump::over(scratch, bytes);
  const auto b = carve<float>(bump, s);
  perf::state().note("volta_bf16_fp32", "BF16 range preserved through explicit FP32 GEMM");
  widen(a.w, b.w, std::size_t(s.n) * s.k, stream);
  record(trace.weights, stream);
  for (int row = 0; row < s.m;) {
    const auto events = trace.chunks.empty() ? ChunkEvents{} : trace.chunks[row / s.chunk_rows];
    const int rows = std::min(s.chunk_rows, s.m - row);
    const auto count = std::size_t(rows) * s.n;
    widen(a.x + std::size_t(row) * s.k, b.x, std::size_t(rows) * s.k, stream);
    record(events.input, stream);
    dense_gemm({.w = b.w, .x = b.x, .y = b.product, .m = rows, .n = s.n, .k = s.k,
                .compute = CUBLAS_COMPUTE_32F_PEDANTIC,
                .workspace = b.workspace, .workspace_bytes = workspace_bytes}, stream);
    record(events.product, stream);
    finish_kernel<<<grid(count), block, 0, stream>>>(b.product, nullptr, nullptr, a.bias,
                                                   a.y + std::size_t(row) * s.n, count, s.n);
    CUDA_CHECK(cudaGetLastError());
    record(events.output, stream);
    row += rows;
  }
}

void int8(Shape s, const Coded& x, const Weight& w, __nv_bfloat16* y,
          void* scratch, std::size_t bytes, cudaStream_t stream, std::int64_t* dots, Trace trace) {
  const auto required = int8_bytes(s);
  validate_trace(trace, s);
  if (bytes < required || x.rows != s.m || x.cols != s.k || w.rows != s.n || w.cols != s.k)
    throw std::runtime_error("compat INT8: shape mismatch or insufficient scratch");
  if (w.rank || w.group_size || w.hadamard || w.w_scale || w.lora_up || w.lora_down || w.smooth_scale ||
      w.block_scale || w.scale_stride || x.rank || x.group_size || x.hadamard || x.group_scale ||
      x.lora_t || x.block_scale || x.scale_stride)
    throw std::runtime_error("compat INT8: only plain ConvRot codes with row scales are supported");
  buffers({y, std::size_t(s.m) * s.n * 2}, {scratch, required},
          {{x.codes, std::size_t(s.m) * s.k}, {w.codes, std::size_t(s.n) * s.k},
           {x.scale, std::size_t(s.m) * 4}, {w.scale, std::size_t(s.n) * 4},
           {w.bias, w.bias ? std::size_t(s.n) * 2 : 0}});
  if (reinterpret_cast<std::uintptr_t>(x.scale) % 4 || reinterpret_cast<std::uintptr_t>(w.scale) % 4 ||
      reinterpret_cast<std::uintptr_t>(w.bias) % 2)
    throw std::runtime_error("compat INT8: misaligned scale/bias");
  if (dots) {
    if (reinterpret_cast<std::uintptr_t>(dots) % 8) throw std::runtime_error("compat INT8: misaligned dots");
    const Region out{dots, std::size_t(s.m) * s.n * 8};
    disjoint(out, {y, std::size_t(s.m) * s.n * 2});
    disjoint(out, {scratch, required});
    for (Region input : {Region{x.codes, std::size_t(s.m) * s.k}, {w.codes, std::size_t(s.n) * s.k},
                         {x.scale, std::size_t(s.m) * 4}, {w.scale, std::size_t(s.n) * 4},
                         {w.bias, w.bias ? std::size_t(s.n) * 2 : 0}})
      if (input.bytes) disjoint(out, input);
  }
  auto bump = Bump::over(scratch, bytes);
  const auto b = carve<__half>(bump, s);
  perf::state().note("volta_int8_split", "provisional K<=1024 FP16 code-dot with INT64 sum");
  convert(static_cast<const std::int8_t*>(w.codes), b.w, std::size_t(s.n) * s.k, stream);
  record(trace.weights, stream);
  for (int row = 0; row < s.m;) {
    const auto events = trace.chunks.empty() ? ChunkEvents{} : trace.chunks[row / s.chunk_rows];
    const int rows = std::min(s.chunk_rows, s.m - row);
    const auto count = std::size_t(rows) * s.n;
    convert(static_cast<const std::int8_t*>(x.codes) + std::size_t(row) * s.k, b.x,
            std::size_t(rows) * s.k, stream);
    record(events.input, stream);
    for (int start = 0; start < s.k;) {
      const int inner = std::min(k_chunk, s.k - start);
      dense_gemm({.w = b.w + start, .x = b.x + start, .y = b.product, .m = rows, .n = s.n, .k = inner,
                  .ab_type = CUDA_R_16F, .ldx = s.k, .workspace = b.workspace,
                  .workspace_bytes = workspace_bytes, .ldw = s.k}, stream);
      sum_kernel<<<grid(count), block, 0, stream>>>(b.product, b.sum, count, start == 0);
      CUDA_CHECK(cudaGetLastError());
      start += inner;
    }
    record(events.product, stream);
    finish_kernel<<<grid(count), block, 0, stream>>>(b.sum, x.scale + row, w.scale, w.bias,
                                                   y + std::size_t(row) * s.n, count, s.n);
    CUDA_CHECK(cudaGetLastError());
    record(events.output, stream);
    if (dots) CUDA_CHECK(cudaMemcpyAsync(dots + std::size_t(row) * s.n, b.sum, count * 8,
                                         cudaMemcpyDeviceToDevice, stream));
    row += rows;
  }
}

}
