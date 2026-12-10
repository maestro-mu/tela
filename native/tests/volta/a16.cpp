#include "check.h"
#include "core/arena.h"
#include "core/cuda_raii.h"
#include "gpu/capability.h"
#include "int8_oracle.h"
#include "kernels/linear/compat/a16.h"

#include <bit>
#include <limits>
#include <semaphore>

using namespace h3;
namespace a16 = linear::compat::a16;

namespace {

__nv_bfloat16 bf(float x) {
  auto v = std::bit_cast<std::uint32_t>(x);
  v += 0x7fff + ((v >> 16) & 1);
  return std::bit_cast<__nv_bfloat16>(std::uint16_t(v >> 16));
}

float fp(__nv_bfloat16 x) { return std::bit_cast<float>(std::uint32_t(std::bit_cast<std::uint16_t>(x)) << 16); }

void case_run(bool coded, int k, float gain, bool bf16_input) {
  constexpr int m = 17, n = 31;
  a16::Plan p{{m, n, k, 7}, 1024 * 1024};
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
      dot += fp(bias[c]);
      const double error = std::abs(double(y[std::size_t(r) * n + c]) - dot);
      check::require(std::isfinite(y[std::size_t(r) * n + c]) && error <= absolute * .002 + std::abs(dot) * 1e-6 + 1e-40,
                     "all-output FP64 canonical rotation/dot/bias bound");
      squared += error * error;
      norm += dot * dot;
      max_abs = std::max(max_abs, error);
    }
  }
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
              coded, k, gain, m * n, std::sqrt(squared / norm), max_abs);
}

void rejection_retry() {
  const a16::Plan p{{3, 4, 256, 2}, 0};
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
    norms();
    memory_recovery();
  });
}
