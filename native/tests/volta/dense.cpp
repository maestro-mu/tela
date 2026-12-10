#include "check.h"
#include "core/arena.h"
#include "core/bump.h"
#include "core/cuda_raii.h"
#include "kernels/attn/compat.h"

#include <algorithm>
#include <array>

using namespace h3;
namespace dense = attn::compat;

namespace {

std::size_t offset(dense::View<__half> view, int b, int row, int head, int d) {
  return b * view.batch_stride + row * view.row_stride + head * view.head_stride + d;
}

void run(int queries, int keys, int heads, int batches, int layout) {
  dense::Shape shape{queries, keys, heads, batches, heads, 128, 128};
  const auto plane = std::size_t(std::max(queries, keys)) * heads * 128;
  std::vector<__half> input(3 * batches * plane);
  std::array<dense::View<__half>, 3> views;
  for (int i = 0; i < 3; ++i) {
    if (layout == 2) views[i] = {input.data() + i * heads * 128, 3 * heads * 128, 128, std::int64_t(3 * plane)};
    else views[i] = {input.data() + i * batches * plane, layout ? 128 : heads * 128,
                    layout ? std::int64_t(plane / heads) : 128, std::int64_t(plane)};
    for (int b = 0; b < batches; ++b) for (int row = 0; row < (i ? keys : queries); ++row)
      for (int head = 0; head < heads; ++head) for (int d = 0; d < 128; ++d)
        views[i].data[offset(views[i], b, row, head, d)] = __float2half_rn(float((row * 31 + d * 7 + head * 17 + b * 13 + i * 11) % 47 - 23) / 32);
  }
  const auto count = std::size_t(batches) * queries * heads * 128;
  const auto lse_count = std::size_t(batches) * heads * queries;
  Arena storage;
  auto measure = Bump::measure();
  measure.alloc<__half>(input.size()); measure.alloc<float>(count); measure.alloc<float>(lse_count);
  storage.resize(measure.bytes());
  auto bump = Bump::over(storage.at(0), storage.capacity());
  auto* device_input = bump.alloc<__half>(input.size());
  auto* output = bump.alloc<float>(count);
  auto* lse = bump.alloc<float>(lse_count);
  gpu::Stream stream = gpu::Stream::create();
  CUDA_CHECK(cudaMemcpyAsync(device_input, input.data(), input.size() * sizeof(__half), cudaMemcpyHostToDevice, stream));
  auto device_views = views;
  for (int i = 0; i < 3; ++i) device_views[i].data = device_input + (views[i].data - input.data());
  dense::Args args{device_views[0], device_views[1], device_views[2],
      {output, heads * 128, 128, std::int64_t(queries) * heads * 128}, lse, 1.f / std::sqrt(128.f)};
  if (layout == 2) args.scale = .137f;
  if (layout == 1) args.out = {output, 128, std::int64_t(queries) * 128, std::int64_t(queries) * heads * 128};
  const auto plan = dense::plan(shape, args, 0);
  Arena scratch;
  scratch.resize(std::max<std::size_t>(256, plan.scratch_bytes));
  auto execute = [&] { dense::attend(plan, args, scratch.at(0), scratch.capacity(), stream); };
  execute();
  std::vector<float> got(count), log(lse_count);
  CUDA_CHECK(cudaMemcpyAsync(got.data(), output, count * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(log.data(), lse, lse_count * sizeof(float), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  double worst = 0, worst_lse = 0;
  for (int b = 0; b < batches; ++b) for (int head = 0; head < heads; ++head) for (int row = 0; row < queries; ++row) {
    std::vector<double> score(keys);
    for (int key = 0; key < keys; ++key) {
      double value = 0;
      for (int d = 0; d < 128; ++d)
        value += double(__half2float(views[0].data[offset(views[0], b, row, head, d)])) *
                 double(__half2float(views[1].data[offset(views[1], b, key, head, d)]));
      score[key] = value * double(args.scale);
    }
    const double peak = *std::max_element(score.begin(), score.end());
    double sum = 0;
    for (auto& value : score) { value = std::exp(value - peak); sum += value; }
    for (int d = 0; d < 128; ++d) {
      double value = 0;
      for (int key = 0; key < keys; ++key)
        value += score[key] * __half2float(views[2].data[offset(views[2], b, key, head, d)]);
      const auto at = b * args.out.batch_stride + row * args.out.row_stride + head * args.out.head_stride + d;
      check::require(std::isfinite(got[at]), "finite Dense output");
      worst = std::max(worst, std::abs(got[at] - value / sum));
    }
    const auto at = (std::size_t(b) * heads + head) * queries + row;
    check::require(std::isfinite(log[at]), "finite LSE");
    worst_lse = std::max(worst_lse, std::abs(log[at] - (peak + std::log(sum))));
  }
  check::require(worst < .002 && worst_lse < .0001, "FP64 oracle with frozen C0 bars");
  cudaGraph_t raw_graph = nullptr;
  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  execute();
  CUDA_CHECK(cudaStreamEndCapture(stream, &raw_graph));
  struct Graph {
    cudaGraph_t graph;
    cudaGraphExec_t exec = nullptr;
    explicit Graph(cudaGraph_t value) : graph(value) {}
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
    ~Graph() noexcept { if (exec) cudaGraphExecDestroy(exec); if (graph) cudaGraphDestroy(graph); }
  } graph{raw_graph};
  CUDA_CHECK(cudaGraphInstantiate(&graph.exec, graph.graph, 0));
  for (int repeat = 0; repeat < 3; ++repeat) {
    CUDA_CHECK(cudaMemsetAsync(output, 0xff, count * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(lse, 0xff, lse_count * sizeof(float), stream));
    CUDA_CHECK(cudaGraphLaunch(graph.exec, stream));
  }
  std::vector<float> replay(count), replay_lse(lse_count);
  CUDA_CHECK(cudaMemcpyAsync(replay.data(), output, count * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(replay_lse.data(), lse, lse_count * sizeof(float), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  check::require(replay == got && replay_lse == log, "bit-exact leaf graph replay");
  auto broken = args;
  broken.scale = std::numeric_limits<float>::quiet_NaN();
  check::require(!check::error_of([&] { dense::attend(plan, broken, scratch.at(0), scratch.capacity(), stream); }).empty(), "reject NaN scale");
  broken = args; broken.out.data = reinterpret_cast<float*>(device_input);
  check::require(!check::error_of([&] { dense::attend(plan, broken, scratch.at(0), scratch.capacity(), stream); }).empty(), "reject output alias");
  broken = args; broken.q.row_stride = 1;
  check::require(!check::error_of([&] { dense::attend(plan, broken, scratch.at(0), scratch.capacity(), stream); }).empty(), "reject invalid stride");
  broken = args; broken.lse = nullptr;
  check::require(!check::error_of([&] { dense::attend(plan, broken, scratch.at(0), scratch.capacity(), stream); }).empty(), "reject null LSE");
  broken = args; broken.lse = output;
  check::require(!check::error_of([&] { dense::attend(plan, broken, scratch.at(0), scratch.capacity(), stream); }).empty(), "reject LSE alias");
  broken = args; broken.q.batch_stride = std::numeric_limits<std::int64_t>::max();
  check::require(!check::error_of([&] { dense::attend(plan, broken, scratch.at(0), scratch.capacity(), stream); }).empty(), "reject span overflow");
  check::require(!check::error_of([&] { dense::bytes({-1, keys, heads, batches, heads, 128, 128}); }).empty(), "reject negative shape");
  for (dense::Shape unsupported : {dense::Shape{queries, keys, heads, batches, heads, 64, 128},
      {queries, keys, heads, batches, heads, 128, 64}, {queries, keys, heads, batches, heads + 1, 128, 128}})
    check::require(!check::error_of([&] { dense::bytes(unsupported); }).empty(), "reject unsupported dimensions/GQA");
  if (!plan.pack_inputs) {
    broken = args; broken.q.data += 1;
    check::require(!check::error_of([&] { dense::attend(plan, broken, scratch.at(0), scratch.capacity(), stream); }).empty(), "reject alignment change after plan");
  }
  if (!plan.pack_output) {
    broken = args; broken.out.data += 1;
    check::require(!check::error_of([&] { dense::attend(plan, broken, scratch.at(0), scratch.capacity(), stream); }).empty(), "reject output alignment change after plan");
  }
  if (plan.scratch_bytes)
    check::require(!check::error_of([&] { dense::attend(plan, args, scratch.at(0), plan.scratch_bytes - 1, stream); }).empty(), "reject insufficient scratch");
  if (plan.scratch_bytes) {
    broken = args; broken.q.data = reinterpret_cast<__half*>(scratch.at(0));
    check::require(!check::error_of([&] { dense::attend(plan, broken, scratch.at(0), scratch.capacity(), stream); }).empty(), "reject scratch alias");
  }
  std::printf("dense q=%d k=%d h=%d b=%d layout=%d max_abs=%.9g lse_abs=%.9g scratch=%zu graph_diff=0\n",
      queries, keys, heads, batches, layout, worst, worst_lse, plan.scratch_bytes);
}

}

int main() {
  return check::run("volta_dense", [] {
    for (int layout : {0, 1, 2}) {
      run(64, 64, 2, 2, layout);
      run(17, 31, 2, 1, layout);
      run(63, 65, 2, 2, layout);
      run(129, 131, 1, 1, layout);
    }
  });
}
