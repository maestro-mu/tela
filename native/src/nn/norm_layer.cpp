#include "nn/norm.h"

#include <stdexcept>

namespace tela::nn {

template <class ActT, class WeightT>
void RmsNorm<ActT, WeightT>::forward(Ctx& c, Tensor<const ActT> x, Tensor<ActT> out) const {
  if (x.rows != out.rows || x.cols != out.cols)
    throw std::invalid_argument("RmsNorm::forward: shape mismatch");
  if (x.empty() || c.is_measuring()) return;
  norm::rms_norm(x.data, weight, x.rows, x.cols, eps, out.data, c.stream);
}

template <class ActT, class WeightT>
void LayerNorm<ActT, WeightT>::forward(Ctx& c, Tensor<const ActT> x, Tensor<ActT> out) const {
  if (x.rows != out.rows || x.cols != out.cols)
    throw std::invalid_argument("LayerNorm::forward: shape mismatch");
  if (x.empty() || c.is_measuring()) return;
  norm::layer_norm(x.data, weight, bias, x.rows, x.cols, eps, out.data, c.stream);
}

template struct RmsNorm<__nv_bfloat16, __nv_bfloat16>;
template struct RmsNorm<__nv_bfloat16, float>;
template struct RmsNorm<__half, __half>;
template struct RmsNorm<__half, float>;
template struct LayerNorm<__nv_bfloat16, float>;
template struct LayerNorm<__half, __half>;
template struct LayerNorm<__half, float>;
template struct LayerNorm<float, __nv_bfloat16>;
template struct LayerNorm<float, float>;

}
