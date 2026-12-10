#include "kernels/attn/compat/layout.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"

#include <cutlass/gemm/device/default_gemm_configuration.h>
#include <cutlass/gemm/kernel/default_gemm.h>
#include "default_fmha.h"

#include <cmath>

namespace h3::attn::compat {
namespace {

using Base = cutlass::gemm::kernel::H3FMHA<cutlass::half_t, cutlass::arch::Sm70, true, 64, 128, 128>;
static_assert(sizeof(cutlass::half_t) == sizeof(__half) && alignof(cutlass::half_t) == alignof(__half));
struct Output : Base::MM1 {
  using OutputTileIterator = cutlass::epilogue::threadblock::PredicatedTileIterator<
      Base::MM1::DefaultEpilogue::OutputTileIterator::ThreadMap, float>;
};
using Kernel = cutlass::gemm::kernel::H3FMHAKernel<Base::MM0, Output, cutlass::half_t,
    float, float, float, true, cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly>;
static_assert(Kernel::kAlignmentQ * sizeof(__half) <= 16 && Kernel::kAlignmentK * sizeof(__half) <= 16 &&
              Kernel::kAlignmentV * sizeof(__half) <= 16 && Output::OutputTileIterator::kElementsPerAccess * sizeof(float) <= 16);

__global__ __launch_bounds__(128, 1) void dense(Kernel::DirectParams params, float* __restrict__ lse) {
  extern __shared__ __align__(16) unsigned char storage[];
  auto& shared = *reinterpret_cast<Kernel::SharedStorage*>(storage);
  Kernel kernel;
  kernel(params, shared);
  const int row = int(blockIdx.x) * 64 + int(threadIdx.x);
  if (threadIdx.x < 64 && row < params.queries)
    lse[std::int64_t(blockIdx.y) * params.queries + row] =
        shared.mi[threadIdx.x] * 0.6931471805599453f + logf(shared.s_prime[threadIdx.x]);
}

template<class T, bool Pack>
__global__ void transfer(View<T> view, T* __restrict__ packed, int rows, int heads, std::size_t count) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += std::size_t(gridDim.x) * blockDim.x) {
    const auto d = i % 128, head = i / 128 % heads, row = i / (128 * heads) % rows;
    const auto batch = i / (std::size_t(128) * heads * rows);
    const auto at = batch * view.batch_stride + row * view.row_stride + head * view.head_stride + d;
    if constexpr (Pack) packed[i] = view.data[at];
    else view.data[at] = packed[i];
  }
}

__half* pack(View<__half> view, __half* target, int rows, Shape s, cudaStream_t stream) {
  if (contiguous(view, rows, s)) return view.data;
  const auto count = std::size_t(s.batches) * rows * s.heads * 128;
  transfer<__half, true><<<512, 256, 0, stream>>>(view, target, rows, s.heads, count);
  CUDA_CHECK(cudaGetLastError());
  return target;
}

void validate(const DensePlan& p, const Args& a, void* scratch, std::size_t size) {
  auto measure = Bump::measure();
  carve(measure, p.shape, p.pack_inputs, p.pack_output);
  const bool pack_inputs = !contiguous(a.q, p.shape.queries, p.shape) ||
      !contiguous(a.k, p.shape.keys, p.shape) || !contiguous(a.v, p.shape.keys, p.shape);
  if (p.device < 0 || p.scratch_bytes != measure.bytes() || size < p.scratch_bytes ||
      (p.scratch_bytes && (!scratch || std::uintptr_t(scratch) % 256)) ||
      p.pack_inputs != pack_inputs || p.pack_output == contiguous(a.out, p.shape.queries, p.shape) ||
      !a.lse || std::uintptr_t(a.lse) % alignof(float) ||
      !std::isfinite(a.scale) || a.scale <= 0)
    throw std::runtime_error("Dense full D128: invalid plan, scale, LSE or scratch");
  const auto q = span(a.q, p.shape.queries, p.shape), k = span(a.k, p.shape.keys, p.shape);
  const auto v = span(a.v, p.shape.keys, p.shape), out = span(a.out, p.shape.queries, p.shape);
  const auto lse = std::size_t(p.shape.batches) * p.shape.heads * p.shape.queries * sizeof(float);
  if (std::uintptr_t(a.lse) > std::numeric_limits<std::uintptr_t>::max() - lse ||
      std::uintptr_t(scratch) > std::numeric_limits<std::uintptr_t>::max() - size)
    throw std::runtime_error("Dense full D128: LSE/scratch span overflow");
  for (auto [data, count] : {std::pair<const void*, std::size_t>{a.q.data, q}, {a.k.data, k},
                           {a.v.data, v}, {a.out.data, out}, {a.lse, lse}})
    if (overlaps(data, count, scratch, size)) throw std::runtime_error("Dense full D128: scratch alias");
  for (auto [data, count] : {std::pair<const void*, std::size_t>{a.q.data, q}, {a.k.data, k}, {a.v.data, v}})
    if (overlaps(data, count, a.out.data, out) || overlaps(data, count, a.lse, lse))
      throw std::runtime_error("Dense full D128: input/output alias");
  if (overlaps(a.out.data, out, a.lse, lse)) throw std::runtime_error("Dense full D128: output/LSE alias");
}

}

DensePlan plan(Shape shape, const Args& layout, int device) {
  validate(shape);
  const bool inputs = !contiguous(layout.q, shape.queries, shape) ||
      !contiguous(layout.k, shape.keys, shape) || !contiguous(layout.v, shape.keys, shape);
  const bool output = !contiguous(layout.out, shape.queries, shape);
  auto measure = Bump::measure();
  carve(measure, shape, inputs, output);
  gpu::DeviceGuard guard(device);
  int major = 0, minor = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
  CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
  if (major != 7 || minor != 0) throw std::runtime_error("Dense full D128 requires sm70");
  CUDA_CHECK(cudaFuncSetAttribute(dense, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  return {shape, measure.bytes(), device, inputs, output};
}

void attend(const DensePlan& p, const Args& a, void* scratch, std::size_t size, cudaStream_t stream) {
  validate(p, a, scratch, size);
  gpu::DeviceGuard guard(p.device);
  auto bump = p.scratch_bytes ? Bump::over(scratch, size) : Bump::measure();
  const auto memory = carve(bump, p.shape, p.pack_inputs, p.pack_output);
  const auto s = p.shape;
  const auto q = pack(a.q, memory.q, s.queries, s, stream);
  const auto k = pack(a.k, memory.k, s.keys, s, stream);
  const auto v = pack(a.v, memory.v, s.keys, s, stream);
  float* out = contiguous(a.out, s.queries, s) ? a.out.data : memory.out;
  Kernel::DirectParams params{reinterpret_cast<cutlass::half_t*>(q),
      reinterpret_cast<cutlass::half_t*>(k), reinterpret_cast<cutlass::half_t*>(v),
      out, s.queries, s.keys, s.heads, a.scale};
  dense<<<dim3((s.queries + 63) / 64, s.batches * s.heads), 128, sizeof(Kernel::SharedStorage), stream>>>(params, a.lse);
  CUDA_CHECK(cudaGetLastError());
  if (out != a.out.data) {
    const auto count = std::size_t(s.batches) * s.queries * s.heads * 128;
    transfer<float, false><<<512, 256, 0, stream>>>(a.out, out, s.queries, s.heads, count);
    CUDA_CHECK(cudaGetLastError());
  }
}

}
