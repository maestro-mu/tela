#include "check.h"
#include "int8_oracle.h"
#include "models/h3/kernels/dit_embed.h"
#include "models/h3/config.h"
#include "models/common/sampler.h"
#include "kernels/norm/f32.h"

#include <limits>

using namespace tela;
namespace {

void fixed_projections() {
  constexpr int rows = 3;
  const int width = model::hidden;
  std::vector<float> x(std::size_t(rows) * model::video_in), bias(width);
  std::vector<__nv_bfloat16> weight(std::size_t(width) * model::video_in);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = float(int(i % 17) - 8) / 32;
  for (std::size_t i = 0; i < weight.size(); ++i) weight[i] = __float2bfloat16_rn(float(int(i % 13) - 6) / 128);
  for (int i = 0; i < width; ++i) bias[i] = float(i % 7) / 128;
  oracle::Buffer<float> dx(x), db(bias), y(std::size_t(rows) * width);
  oracle::Buffer<__nv_bfloat16> dw(weight);
  embed::project(dx.pointer, rows, model::video_in, dw.pointer, db.pointer, y.pointer, nullptr);
  const auto got = y.download();
  for (int r = 0; r < rows; ++r) for (int j = 0; j < width; ++j) {
    double sum = bias[j];
    for (int k = 0; k < model::video_in; ++k) sum += double(x[r * model::video_in + k]) * __bfloat162float(weight[j * model::video_in + k]);
    check::require(got[r * width + j] == float(sum), "FP64 fixed projection full shape and all columns");
  }
}

void heads(bool wide) {
  constexpr int rows = 3;
  const int width = model::hidden;
  std::vector<float> x(std::size_t(rows) * width), modulation(2 * width);
  std::vector<__nv_bfloat16> norm(width);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = float(int(i % 31) - 15) / 32;
  for (int k = 0; k < width; ++k) {
    norm[k] = __float2bfloat16_rn(1.f + float(k % 3) / 32);
    modulation[k] = float(k % 5) / 128;
    modulation[width + k] = float(k % 7) / 128;
  }
  if (wide) for (int r = 0; r < rows; ++r) for (int k = 0; k < width; ++k)
    x[r * width + k] *= r == 0 ? 1e30f : r == 1 ? 1e-30f : 0.f;
  oracle::Buffer<float> dx(x), dm(modulation);
  oracle::Buffer<__nv_bfloat16> dn(norm);
  for (int outputs : {model::video_in, model::audio_in}) {
    std::vector<__nv_bfloat16> w(std::size_t(outputs) * width);
    std::vector<float> bias(outputs);
    for (std::size_t i = 0; i < w.size(); ++i) w[i] = __float2bfloat16_rn(float(int((i * 7 + i / width) % 23) - 11) / 256);
    for (int i = 0; i < outputs; ++i) bias[i] = float(i % 3) / 128;
    oracle::Buffer<__nv_bfloat16> dw(w);
    oracle::Buffer<float> db(bias), y(rows * outputs);
    embed::run_head(dx.pointer, rows, dn.pointer, model::eps, dm.pointer, dm.pointer + width,
                     dw.pointer, db.pointer, outputs, y.pointer, nullptr);
    const auto got = y.download();
    for (int r = 0; r < rows; ++r) {
      double energy = 0;
      for (int k = 0; k < width; ++k) energy += double(x[r * width + k]) * x[r * width + k];
      for (int col = 0; col < outputs; ++col) {
        double sum = bias[col], absolute = std::abs(sum);
        for (int k = 0; k < width; ++k) {
          const double mod = x[r * width + k] / std::sqrt(energy / width + model::eps) * __bfloat162float(norm[k]) *
                             (1 + modulation[width + k]) + modulation[k];
          const double term = mod * __bfloat162float(w[col * width + k]);
          sum += term; absolute += std::abs(term);
        }
        check::require(std::abs(got[r * outputs + col] - sum) <= absolute * 3e-6 + 1e-6,
                       "FP64 W16 full-K final head independent oracle");
      }
    }
  }
}

void modulation() {
  std::vector<float> curve(16), bias(16);
  std::vector<__nv_bfloat16> weight(16 * 8);
  for (std::size_t i = 0; i < curve.size(); ++i) { curve[i] = float(i) / 32; bias[i] = float(i) / 64; }
  for (std::size_t i = 0; i < weight.size(); ++i) weight[i] = __float2bfloat16_rn(float(i % 7) / 16);
  oracle::Buffer<float> dc(curve), db(bias), out(32);
  oracle::Buffer<__nv_bfloat16> dw(weight);
  norm::project_adaln(dc.pointer, 2, dw.pointer, db.pointer, 16, out.pointer, nullptr);
  const auto values = out.download();
  for (int r = 0; r < 2; ++r) for (int c = 0; c < 16; ++c) {
    double sum = bias[c];
    for (int k = 0; k < 8; ++k) sum = std::fma(double(curve[r * 8 + k]), double(__bfloat162float(weight[c * 8 + k])), sum);
    check::require(values[r * 16 + c] == float(sum), "shared AdaLN FP64 eight-coordinate projection");
  }
  check::require(!check::error_of([&] { norm::project_adaln(dc.pointer + 1, 1, dw.pointer, db.pointer, 16, out.pointer, nullptr); }).empty(),
                 "AdaLN keeps canonical input alignment rejection");
}

void scheduler() {
  std::vector<float> x{1, 2, 3, 4}, prediction{4, 3, 2, 1}, noise{.25f, -.5f, 1.f, 2.f};
  const std::vector<float> sigma{1.f, .5f, 0.f};
  oracle::Buffer<float> dx(x), dp(prediction), dn(noise);
  oracle::Buffer<unsigned> status(std::vector<unsigned>{0});
  model::steps::linear(dx.pointer, dp.pointer, nullptr, nullptr, dn.pointer, x.size(), model::step_coeffs(model::Sampler::lcm, sigma, 0), nullptr);
  const auto got = dx.download();
  for (std::size_t i = 0; i < x.size(); ++i) check::require(got[i] == .5f * prediction[i] + .5f * noise[i], "LCM consumes prediction and exact step noise");
  model::steps::linear(dx.pointer, dp.pointer, nullptr, nullptr, nullptr, x.size(), model::step_coeffs(model::Sampler::lcm, sigma, 1), nullptr);
  check::require(dx.download() == prediction, "LCM terminal step consumes current prediction without extra noise");
  norm::f32::check_finite(dx.pointer, x.size(), status.pointer, nullptr);
  check::require(status.download()[0] == 0, "finite prediction status clean");
  prediction[1] = std::numeric_limits<float>::quiet_NaN();
  CUDA_CHECK(cudaMemcpy(dp.pointer, prediction.data(), prediction.size() * sizeof(float), cudaMemcpyHostToDevice));
  norm::f32::check_finite(dp.pointer, x.size(), status.pointer, nullptr);
  norm::f32::check_finite(dx.pointer, x.size(), status.pointer, nullptr);
  check::require(status.download()[0] != 0, "prediction fatal survives subsequent finite scan");
}

}

int main() {
  return check::run("volta_trajectory", [] { fixed_projections(); heads(false); heads(true); modulation(); scheduler(); });
}
