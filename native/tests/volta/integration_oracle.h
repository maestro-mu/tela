#pragma once

#include "check.h"

#include <array>
#include <bit>
#include <algorithm>

namespace block_oracle {

inline double value(__nv_bfloat16 x) {
  return std::bit_cast<float>(std::uint32_t(std::bit_cast<std::uint16_t>(x)) << 16);
}

inline std::vector<double> linear(const std::vector<double>& x, const std::vector<__nv_bfloat16>& w, int rows, int n, int k) {
  std::vector<double> y(std::size_t(rows) * n);
  for (int r = 0; r < rows; ++r) for (int j = 0; j < n; ++j)
    for (int c = 0; c < k; ++c) y[std::size_t(r) * n + j] += x[std::size_t(r) * k + c] * value(w[std::size_t(j) * k + c]);
  return y;
}

inline std::vector<double> norm(std::vector<double> x, int rows, int cols,
                                 const std::vector<__nv_bfloat16>& weight) {
  for (int r = 0; r < rows; ++r) {
    double sum = 0;
    for (int j = 0; j < cols; ++j) sum += x[std::size_t(r) * cols + j] * x[std::size_t(r) * cols + j];
    const double inverse = 1 / std::sqrt(sum / cols + 1e-5f);
    for (int j = 0; j < cols; ++j) x[std::size_t(r) * cols + j] *= inverse * value(weight[j]);
  }
  return x;
}

inline std::vector<double> run(std::vector<double> h, const std::vector<float>& table,
                                const std::vector<std::int32_t>& mods,
                                const std::array<std::vector<__nv_bfloat16>, 4>& weights,
                                const std::vector<__nv_bfloat16>& rms,
                                const std::vector<__nv_bfloat16>& qk_norm,
                                const std::vector<__nv_bfloat16>& rope,
                                std::vector<double>* attention = nullptr) {
  const int rows = int(mods.size());
  const auto ada = [&](const std::vector<double>& input, int phase) {
    auto x = norm(input, rows, 256, rms);
    for (int r = 0; r < rows; ++r) for (int c = 0; c < 256; ++c) {
      const auto at = std::size_t(mods[r]) * 1536 + phase * 256 + c;
      x[std::size_t(r) * 256 + c] = x[std::size_t(r) * 256 + c] * (1 + table[at + 256]) + table[at];
    }
    return x;
  };
  const auto qkv = linear(ada(h, 0), weights[0], rows, 768, 256);
  std::array<std::vector<double>, 3> input;
  for (int part = 0; part < 3; ++part) {
    input[part].resize(std::size_t(rows) * 256);
    for (int r = 0; r < rows; ++r) for (int c = 0; c < 256; ++c)
      input[part][std::size_t(r) * 256 + c] = qkv[std::size_t(r) * 768 + part * 256 + c];
    if (part == 2) continue;
    input[part] = norm(input[part], rows * 2, 128, qk_norm);
    for (int r = 0; r < rows; ++r) for (int head = 0; head < 2; ++head) for (int pair = 0; pair < 48; ++pair) {
      const auto at = std::size_t(r) * 256 + head * 128 + pair;
      const auto rot = (std::size_t(r) * 48 + pair) * 4;
      const double a = input[part][at], b = input[part][at + 48];
      input[part][at] = value(rope[rot]) * a + value(rope[rot + 1]) * b;
      input[part][at + 48] = value(rope[rot + 2]) * a + value(rope[rot + 3]) * b;
    }
  }
  std::vector<double> out(std::size_t(rows) * 256), scores(rows);
  for (int r = 0; r < rows; ++r) for (int head = 0; head < 2; ++head) {
    for (int k = 0; k < rows; ++k) {
      double score = 0;
      for (int j = 0; j < 128; ++j) score += input[0][std::size_t(r) * 256 + head * 128 + j] * input[1][std::size_t(k) * 256 + head * 128 + j];
      scores[k] = score * float(1 / std::sqrt(128.f));
    }
    const double peak = *std::max_element(scores.begin(), scores.end());
    double sum = 0;
    for (auto& score : scores) { score = std::exp(score - peak); sum += score; }
    for (int j = 0; j < 128; ++j) for (int k = 0; k < rows; ++k)
      out[std::size_t(r) * 256 + head * 128 + j] += scores[k] / sum * input[2][std::size_t(k) * 256 + head * 128 + j];
  }
  if (attention) *attention = out;
  out = linear(out, weights[1], rows, 256, 256);
  for (int r = 0; r < rows; ++r) for (int c = 0; c < 256; ++c)
    h[std::size_t(r) * 256 + c] += table[std::size_t(mods[r]) * 1536 + 512 + c] * out[std::size_t(r) * 256 + c];
  const auto dual = linear(ada(h, 3), weights[2], rows, 512, 256);
  for (int r = 0; r < rows; ++r) for (int c = 0; c < 256; ++c) {
    const double gate = dual[std::size_t(r) * 512 + c];
    out[std::size_t(r) * 256 + c] = gate / (1 + std::exp(-gate)) * dual[std::size_t(r) * 512 + 256 + c];
  }
  out = linear(out, weights[3], rows, 256, 256);
  for (int r = 0; r < rows; ++r) for (int c = 0; c < 256; ++c)
    h[std::size_t(r) * 256 + c] += table[std::size_t(mods[r]) * 1536 + 1280 + c] * out[std::size_t(r) * 256 + c];
  return h;
}

inline void compare(const std::vector<float>& actual, const std::vector<double>& expected, double bar = .0001) {
  double squared = 0, denominator = 0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    check::require(std::isfinite(actual[i]), "FP64 block oracle finite output");
    squared += (actual[i] - expected[i]) * (actual[i] - expected[i]);
    denominator += expected[i] * expected[i];
  }
  const double relative = std::sqrt(squared / denominator);
  std::printf("block oracle rows=%zu rel_l2=%.9g\n", actual.size() / 256, relative);
  check::require(relative < bar, "FP64 integrated block full-row/full-column/full-key oracle");
}

}
