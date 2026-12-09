#include "check.h"
#include "core/arena.h"
#include "core/cuda_raii.h"
#include "gpu/capability.h"
#include "int8_oracle.h"
#include "kernels/linear/compat.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <charconv>
#include <limits>
#include <string_view>

using namespace h3;
namespace compat = linear::compat;

namespace {

__nv_bfloat16 bf(float value) {
  auto bits = std::bit_cast<std::uint32_t>(value);
  if ((bits & 0x7fffffff) > 0x7f800000) return std::bit_cast<__nv_bfloat16>(std::uint16_t(0x7fff));
  bits += 0x7fff + ((bits >> 16) & 1);
  return std::bit_cast<__nv_bfloat16>(std::uint16_t(bits >> 16));
}

float fp(__nv_bfloat16 value) {
  return std::bit_cast<float>(std::uint32_t(std::bit_cast<std::uint16_t>(value)) << 16);
}

struct Metrics {
  double max_abs = 0, squared = 0, norm = 0, near_zero = 0;
  std::vector<double> errors;
  int finite = 0, nan = 0, inf = 0;

  void add(float got, float want) {
    if (std::isnan(want)) { check::require(std::isnan(got), "NaN propagation"); ++nan; return; }
    if (std::isinf(want)) { check::require(got == want, "Inf propagation/sign"); ++inf; return; }
    check::require(std::isfinite(got), "unexpected nonfinite output");
    ++finite;
    const double error = std::abs(double(got) - want);
    max_abs = std::max(max_abs, error);
    squared += error * error;
    norm += double(want) * want;
    if (std::abs(want) < 1e-4) near_zero = std::max(near_zero, error);
    errors.push_back(error);
  }

  void print() {
    std::sort(errors.begin(), errors.end());
    const double p99 = errors.empty() ? 0 : errors[std::size_t((errors.size() - 1) * .99)];
    std::printf("\"finite\":%d,\"nan\":%d,\"inf\":%d,\"max_abs\":%.17g,\"rel_l2\":%.17g,"
                "\"p99_abs\":%.17g,\"near_zero_abs\":%.17g", finite, nan, inf, max_abs,
                std::sqrt(squared / (norm ? norm : 1)), p99, near_zero);
  }
};

template <class F>
void timing(F&& run, int warmup, int repeats) {
  for (int i = 0; i < warmup; ++i) run();
  gpu::Event start(cudaEventDefault), stop(cudaEventDefault);
  stop.record(nullptr);
  stop.sync();
  std::vector<float> times;
  double wall = 0;
  for (int i = 0; i < repeats; ++i) {
    const auto begin = std::chrono::steady_clock::now();
    start.record(nullptr);
    run();
    stop.record(nullptr);
    stop.sync();
    wall += std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    times.push_back(ms);
  }
  std::sort(times.begin(), times.end());
  std::printf(",\"warmup\":%d,\"repeats\":%d,\"median_s\":%.9g,\"wall_mean_s\":%.9g",
              warmup, repeats, times[times.size() / 2] / 1000., wall / repeats);
}

template <class F>
void phases(compat::Shape shape, F&& run) {
  gpu::Event start(cudaEventDefault), weights(cudaEventDefault);
  const int chunks = 1 + (shape.m - 1) / shape.chunk_rows;
  std::vector<gpu::Event> owned;
  std::vector<compat::ChunkEvents> events;
  owned.reserve(3 * chunks);
  for (int i = 0; i < chunks; ++i) {
    for (int j = 0; j < 3; ++j) owned.emplace_back(cudaEventDefault);
    events.push_back({owned[3 * i].get(), owned[3 * i + 1].get(), owned[3 * i + 2].get()});
  }
  start.record(nullptr);
  run(compat::Trace{weights.get(), events});
  owned.back().sync();
  const auto elapsed = [](cudaEvent_t a, cudaEvent_t b) {
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    return double(ms) / 1000;
  };
  double input = 0, product = 0, output = 0;
  cudaEvent_t previous = weights.get();
  for (const auto& e : events) {
    input += elapsed(previous, e.input);
    product += elapsed(e.input, e.product);
    output += elapsed(e.product, e.output);
    previous = e.output;
  }
  std::printf(",\"phase_single_warm_call\":{\"weight_cast_s\":%.9g,\"input_cast_s\":%.9g,"
              "\"dot_and_sum_s\":%.9g,\"epilogue_s\":%.9g}", elapsed(start, weights), input, product, output);
}

void conversions() {
  std::vector<__nv_bfloat16> values(65536);
  for (std::size_t i = 0; i < values.size(); ++i) values[i] = std::bit_cast<__nv_bfloat16>(std::uint16_t(i));
  oracle::Buffer<__nv_bfloat16> input(values), rounded(values.size());
  oracle::Buffer<float> expanded(values.size());
  compat::widen(input.pointer, expanded.pointer, values.size(), nullptr);
  compat::round(expanded.pointer, rounded.pointer, values.size(), nullptr);
  auto floats = expanded.download();
  auto back = rounded.download();
  Metrics metrics;
  for (std::size_t i = 0; i < values.size(); ++i) {
    metrics.add(floats[i], fp(values[i]));
    if (std::isnan(fp(values[i]))) check::require(std::isnan(fp(back[i])), "NaN round trip");
    else check::require(std::bit_cast<std::uint16_t>(back[i]) == i, "exact finite/signed-zero round trip");
  }
  std::vector<float> ties;
  for (std::uint32_t high = 0; high < 65536; ++high)
    for (std::uint32_t low : {0x7fffu, 0x8000u, 0x8001u}) ties.push_back(std::bit_cast<float>((high << 16) | low));
  oracle::Buffer<float> tie_input(ties);
  oracle::Buffer<__nv_bfloat16> tie_output(ties.size());
  compat::round(tie_input.pointer, tie_output.pointer, ties.size(), nullptr);
  const auto tie_back = tie_output.download();
  for (std::size_t i = 0; i < ties.size(); ++i)
    if (std::isnan(ties[i])) check::require(std::isnan(fp(tie_back[i])), "round NaN");
    else check::require(std::bit_cast<std::uint16_t>(tie_back[i]) == std::bit_cast<std::uint16_t>(bf(ties[i])), "RNE ties");
  std::printf("{\"test\":\"conversion\",\"patterns\":65536,\"ties\":%zu,", ties.size());
  metrics.print();
  timing([&] { compat::widen(input.pointer, expanded.pointer, values.size(), nullptr); }, 10, 30);
  std::puts("}");
}

void identity() {
  const compat::Shape shape{65536, 1, 1};
  std::vector<__nv_bfloat16> x(shape.m), w{bf(1)};
  for (int i = 0; i < shape.m; ++i) x[i] = std::bit_cast<__nv_bfloat16>(std::uint16_t(i));
  oracle::Buffer<__nv_bfloat16> dx(x), dw(w), dy(x.size());
  Arena scratch;
  scratch.resize(compat::bf16_bytes(shape));
  compat::bf16(shape, {dx.pointer, dw.pointer, nullptr, dy.pointer}, scratch.at(0), scratch.capacity(), nullptr);
  const auto y = dy.download();
  Metrics metrics;
  for (int i = 0; i < shape.m; ++i) {
    metrics.add(fp(y[i]), fp(x[i]));
    if (std::isfinite(fp(x[i]))) check::require(fp(y[i]) == fp(x[i]), "identity preserves isolated BF16 finite values");
  }
  std::printf("{\"test\":\"bf16_identity\",\"patterns\":65536,");
  metrics.print();
  std::puts("}");
}

void bf16_case(compat::Shape s, bool wide, bool benchmark) {
  std::vector<__nv_bfloat16> x(std::size_t(s.m) * s.k), w(std::size_t(s.n) * s.k), bias(s.n);
  const float extremes[] = {0, -0.f, 65504, 65520, 200000, -200000, 0x1p-100f, 0x1p100f};
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = bf(wide ? extremes[i % 8] : float(int(i % 17) - 8) / 8);
  for (std::size_t i = 0; i < w.size(); ++i) w[i] = bf(float(int((i * 7) % 13) - 6) / 8);
  for (int i = 0; i < s.n; ++i) bias[i] = bf(float(i % 3) / 8);
  oracle::Buffer<__nv_bfloat16> dx(x), dw(w), db(bias), dy(std::size_t(s.m) * s.n);
  Arena scratch;
  scratch.resize(compat::bf16_bytes(s));
  const compat::Bf16 args{dx.pointer, dw.pointer, db.pointer, dy.pointer};
  const auto run = [&] { compat::bf16(s, args, scratch.at(0), scratch.capacity(), nullptr); };
  run();
  const auto y = dy.download();
  check::require(std::all_of(y.begin(), y.end(), [](auto value) { return std::isfinite(fp(value)); }), "BF16 outputs finite");
  Metrics metrics;
  for (int row = 0; row < s.m; ++row) for (int col = 0; col < s.n; ++col) {
    if (benchmark && row != 0 && row != s.m / 2 && row != s.m - 1) {
      continue;
    }
    if (benchmark && col != 0 && col != s.n / 2 && col != s.n - 1) continue;
    double sum = 0, absolute = 0;
    for (int k = 0; k < s.k; ++k) {
      const double term = double(fp(x[std::size_t(row) * s.k + k])) * fp(w[std::size_t(col) * s.k + k]);
      sum += term;
      absolute += std::abs(term);
    }
    sum += fp(bias[col]);
    const float want = fp(bf(float(sum))), got = fp(y[std::size_t(row) * s.n + col]);
    metrics.add(got, want);
    const double gamma = (s.k * 0x1p-24) / (1 - s.k * 0x1p-24);
    check::require(std::abs(double(got) - sum) <= gamma * absolute + std::abs(sum) / 256 + 0x1p-133,
                   "FP64 oracle: FP32 reduction bound plus BF16 half ULP");
  }
  std::printf("{\"test\":\"bf16\",\"m\":%d,\"n\":%d,\"k\":%d,\"chunk_rows\":%d,"
              "\"wide\":%s,\"sampled_oracle\":%s,\"fp32_fraction\":1,\"scratch_bytes\":%zu,",
              s.m, s.n, s.k, s.chunk_rows, wide ? "true" : "false", benchmark ? "true" : "false", scratch.capacity());
  metrics.print();
  timing(run, benchmark ? 3 : 10, benchmark ? 5 : 30);
  if (benchmark) phases(s, [&](compat::Trace trace) {
    compat::bf16(s, args, scratch.at(0), scratch.capacity(), nullptr, trace);
  });
  std::puts("}");
  check::require(!check::error_of([&] { compat::bf16(s, args, scratch.at(0), 1, nullptr); }).empty(), "short scratch rejected");
  auto alias = args;
  alias.y = dx.pointer;
  check::require(!check::error_of([&] { compat::bf16(s, alias, scratch.at(0), scratch.capacity(), nullptr); }).empty(), "alias rejected");
}

void int8_case(compat::Shape s, bool worst, bool benchmark) {
  std::vector<std::int8_t> x(std::size_t(s.m) * s.k), w(std::size_t(s.n) * s.k);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = worst ? -128 : std::int8_t(int((i * 37 + 11) % 256) - 128);
  for (std::size_t i = 0; i < w.size(); ++i) w[i] = worst ? -128 : std::int8_t(int((i * 17 + 3) % 256) - 128);
  std::vector<float> sx(s.m), sw(s.n);
  std::vector<__nv_bfloat16> bias(s.n);
  for (int i = 0; i < s.m; ++i) sx[i] = i % 7 == 0 ? 0.f : (i % 3 + 1) / 128.f;
  for (int i = 0; i < s.n; ++i) { sw[i] = (i % 5 + 1) / 256.f; bias[i] = bf((i % 3 - 1) / 8.f); }
  oracle::Buffer<std::int8_t> dx(x), dw(w);
  oracle::Buffer<float> dsx(sx), dsw(sw);
  oracle::Buffer<__nv_bfloat16> db(bias), dy(std::size_t(s.m) * s.n);
  oracle::Buffer<std::int64_t> dots(std::size_t(s.m) * s.n);
  linear::Coded coded{dx.pointer, dsx.pointer, s.m, s.k};
  linear::Weight weight{dw.pointer, dsw.pointer, db.pointer, s.n, s.k};
  Arena scratch;
  scratch.resize(compat::int8_bytes(s));
  compat::int8(s, coded, weight, dy.pointer, scratch.at(0), scratch.capacity(), nullptr, dots.pointer);
  const auto y = dy.download();
  const auto products = dots.download();
  check::require(std::all_of(y.begin(), y.end(), [](auto value) { return std::isfinite(fp(value)); }), "INT8 outputs finite");
  Metrics metrics;
  for (int row = 0; row < s.m; ++row) for (int col = 0; col < s.n; ++col) {
    if (benchmark && (row != 0 && row != s.m / 2 && row != s.m - 1)) continue;
    if (benchmark && (col != 0 && col != s.n / 2 && col != s.n - 1)) continue;
    std::int64_t dot = 0;
    for (int k = 0; k < s.k; ++k) dot += int(x[std::size_t(row) * s.k + k]) * int(w[std::size_t(col) * s.k + k]);
    check::require(products[std::size_t(row) * s.n + col] == dot, "INT64 code-dot must be exact");
    const float scaled = (float(dot) * sx[row]) * sw[col];
    const float want = fp(bf(scaled + fp(bias[col])));
    const float got = fp(y[std::size_t(row) * s.n + col]);
    metrics.add(got, want);
    check::require(got == want, "scale/bias/RNE epilogue matches FP32 oracle");
  }
  std::printf("{\"test\":\"int8\",\"m\":%d,\"n\":%d,\"k\":%d,\"k_chunk\":1024,"
              "\"worst\":%s,\"sampled_oracle\":%s,\"code_dot_max_abs\":0,\"scratch_bytes\":%zu,",
              s.m, s.n, s.k, worst ? "true" : "false", benchmark ? "true" : "false", scratch.capacity());
  metrics.print();
  timing([&] { compat::int8(s, coded, weight, dy.pointer, scratch.at(0), scratch.capacity(), nullptr); },
          benchmark ? 3 : 10, benchmark ? 5 : 30);
  if (benchmark) phases(s, [&](compat::Trace trace) {
    compat::int8(s, coded, weight, dy.pointer, scratch.at(0), scratch.capacity(), nullptr, nullptr, trace);
  });
  std::puts("}");
  weight.rank = 1;
  check::require(!check::error_of([&] {
    compat::int8(s, coded, weight, dy.pointer, scratch.at(0), scratch.capacity(), nullptr);
  }).empty(), "unintegrated LoRA rejected");
}

}

int main(int argc, char** argv) {
  return check::run("volta_leaf", [&] {
    check::require(gpu::read(0).cc == 70, "required V100 sm70 test; absent hardware is a failure, never a skip");
    conversions();
    identity();
    bf16_case({17, 31, 127, 7}, false, false);
    bf16_case({7, 9, 17, 3}, true, false);
    for (int k : {1, 127, 1024, 1025, 6144, 25600}) {
      int8_case({3, 5, k, 2}, false, false);
      int8_case({3, 5, k, 2}, true, false);
    }
    if ((argc == 2 || argc == 3) && std::string_view(argv[1]) == "--production") {
      int rows = 2049;
      if (argc == 3) {
        const std::string_view text(argv[2]);
        const auto parsed = std::from_chars(text.data(), text.data() + text.size(), rows);
        check::require(parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size() && rows > 0,
                       "production rows must be a positive integer");
      }
      for (const auto& [n, k] : {std::pair{21504, 5376}, {5376, 7168}, {28672, 5376}, {5376, 14336}}) {
        bf16_case({rows, n, k}, false, true);
        int8_case({rows, n, k}, false, true);
      }
    } else check::require(argc == 1, "usage: test_volta_leaf [--production [rows]]");
  });
}
