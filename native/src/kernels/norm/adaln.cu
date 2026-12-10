#include "kernels/norm/norm.h"
#include "core/check.h"
#include "core/math.h"

namespace h3::norm {
namespace {

__global__ void project_curve(const float* __restrict__ curve, int n, const __nv_bfloat16* __restrict__ weight,
                              const float* __restrict__ bias, int outputs, float* __restrict__ out) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= outputs) return;
  for (int row = 0; row < n; ++row) {
    double sum = bias[col];
    for (int k = 0; k < 8; ++k)
      sum = fma(double(curve[row * 8 + k]), double(__bfloat162float(weight[std::size_t(col) * 8 + k])), sum);
    out[std::size_t(row) * outputs + col] = __double2float_rn(sum);
  }
}

}

void project_adaln(const float* curve, int n, const __nv_bfloat16* w, const float* bias, int outputs, float* out,
                   cudaStream_t stream) {
  if (!curve || !w || !bias || !out || n <= 0 || outputs <= 0)
    throw std::runtime_error("AdaLN projection: invalid binding or shape");
  if (std::uintptr_t(curve) % 16 || std::uintptr_t(w) % 16 || std::uintptr_t(bias) % alignof(float) || std::uintptr_t(out) % alignof(float))
    throw std::runtime_error("AdaLN projection: misaligned binding");
  project_curve<<<blocks_for(outputs, 256), 256, 0, stream>>>(curve, n, w, bias, outputs, out);
  CUDA_CHECK(cudaGetLastError());
}

}
