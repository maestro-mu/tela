#include <cuda_fp16.h>
#include "kernels/attn/compat/kernel.cuh"

namespace {

template<int keys_per_tile>
__global__ __launch_bounds__(128, 1) void probe(__half* __restrict__ q, __half* __restrict__ k,
                                              float* __restrict__ out, int queries, int keys) {
  using Base = cutlass::gemm::kernel::H3FMHA<cutlass::half_t, cutlass::arch::Sm70, true, 64, keys_per_tile, 128>;
  using QK = typename Base::MM0;
  using Iterator = typename QK::AccumLambdaIterator;
  __shared__ typename QK::Mma::SharedStorage shared;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int first = int(blockIdx.x) * keys_per_tile, count = min(keys_per_tile, keys-first);
  typename QK::IteratorA a(typename QK::IteratorA::Params(typename QK::MmaCore::LayoutA(128)),
      reinterpret_cast<cutlass::half_t*>(q), {queries, 128}, tid, {0, 0});
  typename QK::IteratorB b(typename QK::IteratorB::Params(typename QK::MmaCore::LayoutB(128)),
      reinterpret_cast<cutlass::half_t*>(k) + std::size_t(first)*128, {128, count}, tid, {0, 0});
  typename QK::Mma mma(shared, tid, warp, lane);
  typename QK::Mma::FragmentC score;
  score.clear();
  mma((128 + QK::Mma::Shape::kK-1)/QK::Mma::Shape::kK, score, a, b, score);
  const cutlass::MatrixCoord tile{warp % QK::Mma::WarpCount::kM, warp / QK::Mma::WarpCount::kM};
  auto offset = Iterator::get_lane_offset(lane, warp, tile);
  Iterator::iterateRows(offset, [&](int) {}, [&](int row, int col, int i) {
    if (row < queries && col < count) out[std::size_t(row)*keys+first+col] = score[i];
  }, [&](int) {});
}

}

extern "C" int scaling_qk(__half* q, __half* k, float* out,
                           int queries, int keys, int fast, cudaStream_t stream) {
  if (!q || !k || !out || queries <= 0 || queries > 64 || keys <= 0) return int(cudaErrorInvalidValue);
  if (fast) probe<128><<<(keys+127)/128, 128, 0, stream>>>(q, k, out, queries, keys);
  else probe<64><<<(keys+63)/64, 128, 0, stream>>>(q, k, out, queries, keys);
  return int(cudaGetLastError());
}
