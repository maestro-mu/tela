#include "check.h"
#include "core/arena.h"
#include "core/cuda_raii.h"
#include "gpu/capability.h"
#include "int8_oracle.h"
#include "kernels/linear/compat/a16.h"

#include <bit>
#include <limits>
#include <memory>
#include <semaphore>

using namespace tela;
namespace a16 = linear::compat::a16;

namespace {

__nv_bfloat16 bf(float x) {
  auto v = std::bit_cast<std::uint32_t>(x);
  v += 0x7fff + ((v >> 16) & 1);
  return std::bit_cast<__nv_bfloat16>(std::uint16_t(v >> 16));
}

float fp(__nv_bfloat16 x) { return std::bit_cast<float>(std::uint32_t(std::bit_cast<std::uint16_t>(x)) << 16); }

struct Error {
  double relative = 0, absolute = 0;
};

Error compare(const std::vector<float>& x, const std::vector<float>& y,
              const std::vector<std::int8_t>& codes, const std::vector<__nv_bfloat16>& weights,
              const std::vector<float>& scale, const std::vector<__nv_bfloat16>& bias,
              int m, int n, int k, bool coded) {
  double squared = 0, norm = 0, max_abs = 0;
  for (int r = 0; r < m; ++r) {
    std::vector<double> row(x.begin() + std::size_t(r) * k, x.begin() + std::size_t(r + 1) * k);
    if (coded) row = oracle::rotate(row);
    for (int c = 0; c < n; ++c) {
      double dot = 0, absolute = 0;
      for (int j = 0; j < k; ++j) {
        const double term = row[j] * (coded ? double(codes[std::size_t(c) * k + j]) * scale[c] : fp(weights[std::size_t(c) * k + j]));
        dot += term;
        absolute += std::abs(term);
      }
      if (!bias.empty()) dot += fp(bias[c]);
      const double error = std::abs(double(y[std::size_t(r) * n + c]) - dot);
      check::require(std::isfinite(y[std::size_t(r) * n + c]) && error <= absolute * .002 + std::abs(dot) * 1e-6 + 1e-40,
                     "all-output FP64 canonical rotation/dot/bias bound");
      squared += error * error;
      norm += dot * dot;
      max_abs = std::max(max_abs, error);
    }
  }
  return {norm ? std::sqrt(squared / norm) : std::sqrt(squared), max_abs};
}

void case_run(bool coded, int k, float gain, bool bf16_input) {
  constexpr int m = 17, n = 31;
  a16::Plan p{{m, n, k, 7}, 1024 * 1024};
  p.policy = a16::NumericPolicy::strict;
  gpu::Stream stream = gpu::Stream::create(false, true);
  a16::Binding binding{1, 1, 0, stream.get()};
  std::vector<float> x(std::size_t(m) * k), scale(n);
  std::vector<std::int8_t> codes(std::size_t(n) * k);
  std::vector<__nv_bfloat16> weights(codes.size()), bias(n);
  oracle::Random rng(702026);
  for (auto& v : x) v = float(rng.gaussian()) * gain;
  for (std::size_t i = 0; i < codes.size(); ++i) {
    codes[i] = std::int8_t(int(i * 37 % 256) - 128);
    weights[i] = bf(float(codes[i]) / 128);
  }
  for (int i = 0; i < n; ++i) { scale[i] = float(i + 1) / 1024; bias[i] = bf(float(i % 3) / 8); }
  std::vector<__nv_bfloat16> xb(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) { xb[i] = bf(x[i]); if (bf16_input) x[i] = fp(xb[i]); }
  oracle::Buffer<__nv_bfloat16> dxb(xb);
  oracle::Buffer<float> dx(x), ds(scale), dy(std::size_t(m) * n);
  oracle::Buffer<std::int8_t> dw(codes);
  oracle::Buffer<__nv_bfloat16> d16(weights), db(bias), y16(std::size_t(m) * n);
  oracle::Buffer<unsigned> status(1);
  Arena snapshot, scratch;
  snapshot.resize(a16::weight_bytes(n, k));
  scratch.resize(a16::scratch_bytes(p));
  linear::Weight source{dw.pointer, ds.pointer, db.pointer, n, k};
  const auto prepared = coded ? a16::prepare(source, binding, snapshot.at(0), snapshot.capacity()) :
      a16::prepare(d16.pointer, db.pointer, n, k, binding, snapshot.at(0), snapshot.capacity());
  const auto run = [&] {
    if (bf16_input) a16::multiply(p, prepared, binding, dxb.pointer, dy.pointer, status.pointer, scratch.at(0), scratch.capacity());
    else a16::multiply(p, prepared, binding, dx.pointer, dy.pointer, status.pointer, scratch.at(0), scratch.capacity());
  };
  run();
  const auto y = dy.download();
  check::require(status.download()[0] == 0, "finite ordinary/tiny rows admitted");
  const auto error = compare(x, y, codes, weights, scale, bias, m, n, k, coded);
  check::require(!check::error_of([&] { a16::multiply(p, prepared, binding, dx.pointer, dy.pointer, status.pointer,
      scratch.at(0), a16::scratch_bytes(p) - 1); }).empty(), "short scratch rejected before launch");
  check::require(!check::error_of([&] {
    if (coded) a16::prepare(source, binding, snapshot.at(0), a16::weight_bytes(n, k) - 1);
    else a16::prepare(d16.pointer, db.pointer, n, k, binding, snapshot.at(0), a16::weight_bytes(n, k) - 1);
  }).empty(), "short immutable snapshot rejected before launch");
  check::require(!check::error_of([&] { a16::multiply(p, prepared, binding, dx.pointer, dy.pointer, status.pointer,
      status.pointer, scratch.capacity()); }).empty(), "status cannot overlap scratch");
  check::require(!check::error_of([&] { a16::scratch_bytes({{0, n, k, 7}, 0}); }).empty(), "invalid dimensions rejected");
  auto stale = binding;
  ++stale.version;
  check::require(!check::error_of([&] { a16::multiply(p, prepared, stale, dx.pointer, dy.pointer, status.pointer,
      scratch.at(0), scratch.capacity()); }).empty(), "stale source rejected");
  stale = binding;
  ++stale.generation;
  check::require(!check::error_of([&] { a16::multiply(p, prepared, stale, dx.pointer, dy.pointer, status.pointer,
      scratch.at(0), scratch.capacity()); }).empty(), "stale arena generation rejected");
  stale = binding;
  stale.stream = nullptr;
  check::require(!check::error_of([&] { a16::multiply(p, prepared, stale, dx.pointer, dy.pointer, status.pointer,
      scratch.at(0), scratch.capacity()); }).empty(), "different consumer stream rejected");
  stale = binding;
  stale.device = 1;
  check::require(!check::error_of([&] { a16::multiply(p, prepared, stale, dx.pointer, dy.pointer, status.pointer,
      scratch.at(0), scratch.capacity()); }).empty(), "foreign device rejected");
  check::require(!check::error_of([&] { a16::multiply(p, prepared, binding, x.data(), dy.pointer, status.pointer,
      scratch.at(0), scratch.capacity()); }).empty(), "host input rejected before kernel launch");
  check::require(!check::error_of([&] { a16::multiply(p, prepared, binding, dx.pointer, dx.pointer, status.pointer,
      scratch.at(0), scratch.capacity()); }).empty(), "alias rejected");
  run();
  CUDA_CHECK(cudaStreamBeginCapture(binding.stream, cudaStreamCaptureModeGlobal));
  run();
  cudaGraph_t graph = nullptr;
  CUDA_CHECK(cudaStreamEndCapture(binding.stream, &graph));
  cudaGraphExec_t executable = nullptr;
  CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
  for (int i = 0; i < 3; ++i) {
    CUDA_CHECK(cudaMemsetAsync(scratch.at(0), 0xff, scratch.capacity(), nullptr));
    CUDA_CHECK(cudaMemsetAsync(status.pointer, 0xff, sizeof(unsigned), nullptr));
    CUDA_CHECK(cudaGraphLaunch(executable, binding.stream));
    check::require(dy.download() == y && status.download()[0] == 0, "graph poison/replay bit exact");
  }
  CUDA_CHECK(cudaGraphExecDestroy(executable));
  CUDA_CHECK(cudaGraphDestroy(graph));
  p.bf16_output = true;
  scratch.resize(a16::scratch_bytes(p));
  if (bf16_input) a16::multiply(p, prepared, binding, dxb.pointer, y16.pointer, status.pointer, scratch.at(0), scratch.capacity());
  else a16::multiply(p, prepared, binding, dx.pointer, y16.pointer, status.pointer, scratch.at(0), scratch.capacity());
  const auto rounded = y16.download();
  for (std::size_t i = 0; i < y.size(); ++i)
    check::require(fp(rounded[i]) == fp(bf(y[i])), "BF16 output explicit rounding boundary");
  auto fresh = binding;
  ++fresh.version;
  ++fresh.generation;
  const auto refreshed = coded ? a16::prepare(source, fresh, snapshot.at(0), snapshot.capacity()) :
      a16::prepare(d16.pointer, db.pointer, n, k, fresh, snapshot.at(0), snapshot.capacity());
  p.bf16_output = false;
  if (bf16_input) a16::multiply(p, refreshed, fresh, dxb.pointer, dy.pointer, status.pointer, scratch.at(0), scratch.capacity());
  else a16::multiply(p, refreshed, fresh, dx.pointer, dy.pointer, status.pointer, scratch.at(0), scratch.capacity());
  check::require(status.download()[0] == 0 && dy.download() == y, "graph destroyed then versioned reprepare preserves output");
  std::printf("a16 coded=%d k=%d gain=%.9g all=%d rel_l2=%.9g max_abs=%.9g graph_diff=0\n",
              coded, k, gain, m * n, error.relative, error.absolute);
}

struct PolicyFixture {
  int m = 3, n = 4, k;
  bool coded;
  gpu::Stream stream = gpu::Stream::create(false, true);
  a16::Binding binding{1, 1, 0, stream.get()};
  std::vector<float> x, scales;
  std::vector<std::int8_t> codes;
  std::vector<__nv_bfloat16> weights;
  oracle::Buffer<float> dx, ds, dy;
  oracle::Buffer<std::int8_t> dw;
  oracle::Buffer<__nv_bfloat16> d16, dxb;
  oracle::Buffer<unsigned> status{1}, warnings{1};
  Arena snapshot, scratch;
  a16::Plan plan;
  a16::Prepared weight;

  explicit PolicyFixture(bool quantized, bool tiny_weights = false) : k(quantized ? 512 : 513), coded(quantized),
      x(std::size_t(m) * k, 1), scales(n, 1), codes(std::size_t(n) * k, 1), weights(codes.size(), bf(1)),
      dx(x), ds(scales), dy(std::size_t(m) * n), dw(codes), d16(weights), dxb(x.size()), plan{{m, n, k, 2}, 0} {
    if (tiny_weights) {
      for (int j = 256; j < k; ++j) weights[j] = bf(1.111e-9f);
      CUDA_CHECK(cudaMemcpy(d16.pointer, weights.data(), weights.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    }
    snapshot.resize(a16::weight_bytes(n, k)); scratch.resize(a16::scratch_bytes(plan));
    weight = coded ? a16::prepare({dw.pointer, ds.pointer, nullptr, n, k}, binding, snapshot.at(0), snapshot.capacity()) :
        a16::prepare(d16.pointer, nullptr, n, k, binding, snapshot.at(0), snapshot.capacity());
    plan.warnings = warnings.pointer;
  }

  void upload(bool bf16_input = false) {
    if (bf16_input) {
      std::vector<__nv_bfloat16> rounded(x.size());
      for (std::size_t i = 0; i < x.size(); ++i) { rounded[i] = bf(x[i]); x[i] = fp(rounded[i]); }
      CUDA_CHECK(cudaMemcpy(dxb.pointer, rounded.data(), rounded.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    } else CUDA_CHECK(cudaMemcpy(dx.pointer, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
  }
  void run(bool bf16_input = false) {
    if (bf16_input) a16::multiply(plan, weight, binding, dxb.pointer, dy.pointer, status.pointer, scratch.at(0), scratch.capacity());
    else a16::multiply(plan, weight, binding, dx.pointer, dy.pointer, status.pointer, scratch.at(0), scratch.capacity());
  }
  Error compare_output() const { return compare(x, dy.download(), codes, weights, scales, {}, m, n, k, coded); }

  void approximate() {
    std::fill(x.begin(), x.end(), 1.f);
    if (coded) for (int j = 256; j < k; ++j) x[j] = 1.111e-9f;
    else {
      x[0] = 2048;
      for (int j = 1; j < k; ++j) x[j] = 1.2345e-5f;
    }
  }
};

void policy_rounding(bool coded, bool tiny_weights, bool bf16_input) {
  PolicyFixture f(coded, tiny_weights);
  if (!tiny_weights) f.approximate();
  f.upload(bf16_input);
  std::vector<float> normal;
  for (auto policy : {a16::NumericPolicy::normal, a16::NumericPolicy::strict, a16::NumericPolicy::diagnostic}) {
    f.plan.policy = policy;
    f.run(bf16_input);
    const auto code = f.status.download()[0], warning = f.warnings.download()[0];
    const auto y = f.dy.download();
    check::require(code == (policy == a16::NumericPolicy::strict ? unsigned(a16::range_loss) : 0u), "only strict rejects ordinary half rounding");
    check::require(warning == (policy == a16::NumericPolicy::diagnostic ? unsigned(a16::range_loss) : 0u), "A16 quality warning separated from status");
    if (policy == a16::NumericPolicy::strict) {
      for (int row = 0; row < f.m; ++row) for (int col = 0; col < f.n; ++col)
        check::require(std::isnan(y[row * f.n + col]) == (tiny_weights ? col == 0 : row == 0), "strict poison remains row/column isolated");
    } else {
      const auto error = f.compare_output();
      check::require(error.relative <= .004, "normal A16 rounding versus unchanged FP64 oracle");
      if (policy == a16::NumericPolicy::normal) normal = y;
      else check::require(y == normal, "A16 diagnostic output bit-exact with normal");
      std::printf("a16 policy_rounding coded=%d snapshot_quality=%d bf16_input=%d policy=%d status=%u warning=%u rel_l2=%.9g max_abs=%.9g\n",
          coded, tiny_weights, bf16_input, int(policy), code, warning, error.relative, error.absolute);
    }
  }
}

void policy_graph(bool coded, a16::NumericPolicy policy) {
  PolicyFixture f(coded);
  f.plan.policy = policy;
  cudaGraph_t captured = nullptr;
  CUDA_CHECK(cudaStreamBeginCapture(f.stream, cudaStreamCaptureModeGlobal));
  f.run();
  CUDA_CHECK(cudaStreamEndCapture(f.stream, &captured));
  std::unique_ptr<std::remove_pointer_t<cudaGraph_t>, decltype(&cudaGraphDestroy)> graph(captured, cudaGraphDestroy);
  cudaGraphExec_t instantiated = nullptr;
  CUDA_CHECK(cudaGraphInstantiate(&instantiated, graph.get(), nullptr, nullptr, 0));
  std::unique_ptr<std::remove_pointer_t<cudaGraphExec_t>, decltype(&cudaGraphExecDestroy)> executable(instantiated, cudaGraphExecDestroy);
  enum class Contents { clean, rounded, invalid };
  for (auto contents : {Contents::clean, Contents::rounded, Contents::invalid, Contents::clean, Contents::invalid}) {
    if (contents == Contents::clean) std::fill(f.x.begin(), f.x.end(), 1.f);
    else f.approximate();
    if (contents == Contents::invalid) f.x[f.k] = NAN;
    f.upload();
    CUDA_CHECK(cudaMemsetAsync(f.status.pointer, 0xff, sizeof(unsigned), f.stream));
    CUDA_CHECK(cudaMemsetAsync(f.warnings.pointer, 0xff, sizeof(unsigned), f.stream));
    CUDA_CHECK(cudaMemsetAsync(f.scratch.at(0), 0xff, f.scratch.capacity(), f.stream));
    CUDA_CHECK(cudaGraphLaunch(executable.get(), f.stream));
    const auto code = f.status.download()[0], warning = f.warnings.download()[0];
    const bool rounded = contents != Contents::clean, invalid = contents == Contents::invalid;
    check::require((code & a16::nonfinite) == (invalid ? unsigned(a16::nonfinite) : 0u), "A16 fatal input never becomes warning");
    check::require((code & a16::overflow) == (invalid ? unsigned(a16::overflow) : 0u), "A16 nonfinite packed operand is unconditionally fatal");
    check::require((code & a16::range_loss) == (policy == a16::NumericPolicy::strict && rounded ? unsigned(a16::range_loss) : 0u),
        "A16 strict graph retains legacy rejection");
    check::require(warning == (policy == a16::NumericPolicy::diagnostic && rounded ? unsigned(a16::range_loss) : 0u),
        "A16 warning resets across graph failure/success");
    const auto y = f.dy.download();
    for (int row = 0; row < f.m; ++row) for (int col = 0; col < f.n; ++col) {
      const bool poisoned = (invalid && row == 1) || (policy == a16::NumericPolicy::strict && rounded && row == 0);
      check::require(std::isnan(y[row * f.n + col]) == poisoned, "A16 graph preserves poison isolation with warnings");
    }
    if (!code) f.compare_output();
  }
  std::printf("a16 policy_graph coded=%d policy=%d transitions=5 status_warning_reset=pass poison_isolation=pass\n", coded, int(policy));
}

void policy_invalid() {
  check::require(a16::Plan{}.policy == a16::NumericPolicy::normal, "A16 normal policy default");
  PolicyFixture f(false);
  auto p = f.plan;
  const auto rejected = [&] {
    check::require(!check::error_of([&] { a16::multiply(p, f.weight, f.binding, f.dx.pointer, f.dy.pointer, f.status.pointer,
        f.scratch.at(0), f.scratch.capacity()); }).empty(), "invalid A16 numeric policy/warning binding rejected");
  };
  p.policy = static_cast<a16::NumericPolicy>(-1); rejected();
  p = f.plan; p.policy = a16::NumericPolicy::diagnostic; p.warnings = nullptr; rejected();
  p = f.plan; p.warnings = f.status.pointer; rejected();
  p = f.plan; p.warnings = reinterpret_cast<unsigned*>(f.dy.pointer); rejected();
  p = f.plan; p.warnings = reinterpret_cast<unsigned*>(f.dx.pointer); rejected();
  p = f.plan; p.warnings = reinterpret_cast<unsigned*>(f.snapshot.at(0)); rejected();
  p = f.plan; p.warnings = reinterpret_cast<unsigned*>(f.scratch.at(0)); rejected();
  p = f.plan; unsigned host_warning = 0; p.warnings = &host_warning; rejected();
  p = f.plan; p.warnings = reinterpret_cast<unsigned*>(f.scratch.at(1)); rejected();
}

void policy_output_overflow(a16::NumericPolicy policy) {
  PolicyFixture f(false);
  for (int row = 0; row < f.m; ++row) {
    f.x[row * f.k] = std::ldexp(1.9990234375f, 127);
    f.x[row * f.k + 1] = std::ldexp(3.f, 92);
  }
  f.upload();
  f.plan.policy = policy; f.plan.bf16_output = true;
  f.scratch.resize(a16::scratch_bytes(f.plan));
  oracle::Buffer<__nv_bfloat16> output(std::size_t(f.m) * f.n);
  a16::multiply(f.plan, f.weight, f.binding, f.dx.pointer, output.pointer, f.status.pointer, f.scratch.at(0), f.scratch.capacity());
  check::require((f.status.download()[0] & a16::overflow) != 0, "A16 BF16 output overflow remains fatal despite quality warning");
  check::require(f.warnings.download()[0] == (policy == a16::NumericPolicy::diagnostic ? unsigned(a16::range_loss) : 0u), "A16 mixed warning and output failure");
  const auto result = output.download();
  check::require(std::all_of(result.begin(), result.end(), [](auto v) { return std::isnan(fp(v)); }), "A16 BF16 overflow output poison");
}

void metadata_result(PolicyFixture& f, unsigned expected) {
  f.run();
  check::require((f.status.download()[0] & expected) != 0, "A16 weight/scale failure never becomes a warning");
  check::require(f.warnings.download()[0] == 0, "A16 hard metadata failure is not approximation loss");
  const auto y = f.dy.download();
  for (int row = 0; row < f.m; ++row) for (int col = 0; col < f.n; ++col)
    check::require(col == 0 ? std::isnan(y[row * f.n + col]) : std::isfinite(y[row * f.n + col]), "A16 bad metadata poison remains column isolated");
}

void policy_metadata(a16::NumericPolicy policy) {
  PolicyFixture f(true);
  f.plan.policy = policy;
  linear::Weight source{f.dw.pointer, f.ds.pointer, nullptr, f.n, f.k};
  for (float invalid : {-1.f, 0.f, NAN, INFINITY}) {
    f.scales[0] = invalid;
    CUDA_CHECK(cudaMemcpy(f.ds.pointer, f.scales.data(), f.scales.size() * sizeof(float), cudaMemcpyHostToDevice));
    ++f.binding.version;
    f.weight = a16::prepare(source, f.binding, f.snapshot.at(0), f.snapshot.capacity());
    metadata_result(f, a16::invalid_scale);
  }
  f.scales[0] = 1;
  CUDA_CHECK(cudaMemcpy(f.ds.pointer, f.scales.data(), f.scales.size() * sizeof(float), cudaMemcpyHostToDevice));
  std::vector<__nv_bfloat16> bias(f.n, bf(0)); bias[0] = bf(NAN);
  oracle::Buffer<__nv_bfloat16> device_bias(bias);
  source.bias = device_bias.pointer;
  ++f.binding.version;
  f.weight = a16::prepare(source, f.binding, f.snapshot.at(0), f.snapshot.capacity());
  metadata_result(f, a16::nonfinite);
  PolicyFixture g(false);
  g.plan.policy = policy;
  g.weights[0] = bf(NAN);
  CUDA_CHECK(cudaMemcpy(g.d16.pointer, g.weights.data(), g.weights.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  ++g.binding.version;
  g.weight = a16::prepare(g.d16.pointer, nullptr, g.n, g.k, g.binding, g.snapshot.at(0), g.snapshot.capacity());
  metadata_result(g, a16::nonfinite);
}

void rejection_retry() {
  const a16::Plan p{{3, 4, 256, 2}, 0, false, a16::NumericPolicy::strict};
  const gpu::Stream stream = gpu::Stream::create(false, true);
  a16::Binding binding{1, 1, 0, stream.get()};
  std::vector<float> x(3 * 256, 1), scales(4, 1);
  std::vector<std::int8_t> codes(4 * 256, 1);
  oracle::Buffer<float> dx(x), ds(scales), dy(12);
  oracle::Buffer<std::int8_t> dw(codes);
  oracle::Buffer<unsigned> status(1);
  Arena snapshot, scratch;
  snapshot.resize(a16::weight_bytes(4, 256));
  scratch.resize(a16::scratch_bytes(p));
  linear::Weight source{dw.pointer, ds.pointer, nullptr, 4, 256};
  auto w = a16::prepare(source, binding, snapshot.at(0), snapshot.capacity());
  const auto run = [&] { a16::multiply(p, w, binding, dx.pointer, dy.pointer, status.pointer, scratch.at(0), scratch.capacity()); };
  for (int i = 0; i < 256; ++i) x[i] = i % 2 ? -1.f : 1.f;
  CUDA_CHECK(cudaMemcpy(dx.pointer, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
  run();
  check::require(status.download()[0] == 0 && dy.download()[0] == 0.f, "canonical rotation cancellation retains exact zero");
  x.assign(x.size(), 1.f);
  for (float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
    x[0] = bad;
    CUDA_CHECK(cudaMemcpy(dx.pointer, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    run();
    check::require(status.download()[0] & a16::nonfinite, "nonfinite rejected explicitly");
    const auto out = dy.download();
    check::require(std::isnan(out[0]) && std::isfinite(out[4]), "bad row poison isolated");
  }
  x.assign(x.size(), 1e-30f);
  x[0] = 1e30f;
  CUDA_CHECK(cudaMemcpy(dx.pointer, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
  run();
  check::require(status.download()[0] & a16::range_loss, "wide dynamic row cannot silently lose tiny terms");
  x.assign(x.size(), 1);
  CUDA_CHECK(cudaMemcpy(dx.pointer, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
  run();
  check::require(status.download()[0] == 0 && std::isfinite(dy.download()[0]), "failed invocation then valid retry");
  for (float invalid : {-1.f, 0.f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
    ++binding.version;
    scales[0] = invalid;
    CUDA_CHECK(cudaMemcpy(ds.pointer, scales.data(), scales.size() * 4, cudaMemcpyHostToDevice));
    w = a16::prepare(source, binding, snapshot.at(0), snapshot.capacity());
    run();
    check::require(status.download()[0] & a16::invalid_scale, "invalid scale classified");
  }
  source.rank = 1;
  check::require(!check::error_of([&] { a16::prepare(source, binding, snapshot.at(0), snapshot.capacity()); }).empty(),
                 "branch LoRA must use original basis outside this component");
}

void memory_recovery() {
  gpu::Stream stream = gpu::Stream::create(false, true);
  const a16::Binding binding{1, 1, 0, stream.get()};
  oracle::Buffer<float> x(std::vector<float>(129 * 256, 1)), y(129 * 31), scale(std::vector<float>(31, 1));
  oracle::Buffer<std::int8_t> codes(std::vector<std::int8_t>(31 * 256, 1));
  oracle::Buffer<unsigned> status(1);
  const linear::Weight source{codes.pointer, scale.pointer, nullptr, 31, 256};
  auto attempt = [&](int rows, int inject) {
    Arena snapshot, scratch;
    gpu::StreamSyncGuard lease(stream);
    const a16::Plan p{{rows, 31, 256, 32}, 0};
    if (inject == 0) throw std::bad_alloc();
    snapshot.resize(a16::weight_bytes(31, 256));
    const auto w = a16::prepare(source, binding, snapshot.at(0), snapshot.capacity());
    if (inject == 1) throw std::bad_alloc();
    scratch.resize(a16::scratch_bytes(p));
    if (inject == 2) throw std::bad_alloc();
    a16::multiply(p, w, binding, x.pointer, y.pointer, status.pointer, scratch.at(0), scratch.capacity());
    if (inject == 3) throw std::bad_alloc();
  };
  for (int rows : {17, 1, 129, 17}) attempt(rows, -1);
  std::size_t before = 0, total = 0, after = 0;
  CUDA_CHECK(cudaMemGetInfo(&before, &total));
  {
    std::vector<Arena> fragments(16);
    for (std::size_t i = 0; i < fragments.size(); ++i) fragments[i].resize((i + 1) * 65536);
    for (std::size_t i = 0; i < fragments.size(); i += 2) fragments[i].resize(0);
    for (int rows : {17, 1, 129, 17}) attempt(rows, -1);
  }
  for (int repeat = 0; repeat < 2; ++repeat) for (int rows : {17, 1, 129, 17}) {
    for (int inject = 0; inject < 4; ++inject) {
      bool failed = false;
      try { attempt(rows, inject); } catch (const std::bad_alloc&) { failed = true; }
      check::require(failed, "allocation-boundary failure injected");
      attempt(rows, -1);
      check::require(status.download()[0] == 0 && y.download()[0] == 256, "allocation failure cleanup and retry");
    }
  }
  CUDA_CHECK(cudaMemGetInfo(&after, &total));
  check::require(before == after, "zero allocation/shape-transition VRAM leak after warmup");
  struct Gate { std::binary_semaphore arrived{0}, release{0}; } gate;
  gpu::Event done = gpu::Event::create();
  CUDA_CHECK(cudaLaunchHostFunc(stream, [](void* p) {
    auto& g = *static_cast<Gate*>(p);
    g.arrived.release();
    g.release.acquire();
  }, &gate));
  done.record(stream);
  gate.arrived.acquire();
  const bool pending = !done.query();
  gate.release.release();
  done.sync();
  check::require(pending, "lease stays pending until stream consumer completes");
  std::printf("memory_recovery injected=32 retries=32 delta_free=%lld total=%zu\n", static_cast<long long>(before) - static_cast<long long>(after), total);
}

void norms() {
  constexpr int rows = 5, cols = 257;
  std::vector<float> x(rows * cols);
  const float gains[] = {0, 1e-30f, 1, 200000, 1e30f};
  for (int r = 0; r < rows; ++r) for (int c = 0; c < cols; ++c) x[r * cols + c] = gains[r] * float(c % 7 - 3);
  oracle::Buffer<float> dx(x), dy(x.size());
  a16::rms_norm(dx.pointer, nullptr, dy.pointer, rows, cols, 1e-5f, nullptr);
  const auto y = dy.download();
  for (int r = 0; r < rows; ++r) {
    double ss = 0;
    for (int c = 0; c < cols; ++c) ss += double(x[r * cols + c]) * x[r * cols + c];
    const double denominator = std::sqrt(ss / cols + 1e-5f);
    for (int c = 0; c < cols; ++c)
      check::require(std::abs(y[r * cols + c] - x[r * cols + c] / denominator) <= 5e-7, "peak RMSNorm FP64 oracle");
  }
}

}

int main() {
  return check::run("volta_a16", [] {
    check::require(gpu::read(0).cc == 70, "required V100 hardware");
    for (bool bf16_input : {false, true}) for (float gain : {1.f, 200000.f, 0x1p-130f}) {
      case_run(true, 256, gain, bf16_input);
      case_run(false, 513, gain, bf16_input);
    }
    rejection_retry();
    policy_invalid();
    for (bool bf16_input : {false, true}) {
      policy_rounding(true, false, bf16_input);
      policy_rounding(false, false, bf16_input);
      policy_rounding(false, true, bf16_input);
    }
    for (auto policy : {a16::NumericPolicy::normal, a16::NumericPolicy::strict, a16::NumericPolicy::diagnostic}) {
      policy_graph(false, policy);
      policy_graph(true, policy);
      policy_metadata(policy);
    }
    policy_output_overflow(a16::NumericPolicy::normal);
    policy_output_overflow(a16::NumericPolicy::diagnostic);
    norms();
    memory_recovery();
  });
}
