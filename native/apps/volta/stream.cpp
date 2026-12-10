#include "core/arena.h"
#include "core/bump.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "models/h3/config.h"
#include "models/h3/dense.h"
#include "models/common/vram.h"
#include "nn/f32/linear.h"

#include <nlohmann/json.hpp>

#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>

namespace {

using namespace h3;
using Json = nlohmann::json;
namespace a16 = linear::compat::a16;
enum class Source { pageable, pinned, staged };

struct HostBlock {
  std::vector<Copy> copies;
  std::map<std::string, std::size_t> offsets;
  std::size_t bytes = 0, codes = 0, scale = 0;
};

HostBlock layout(const Safetensors& file, int block) {
  HostBlock result;
  const std::string prefix = "blocks." + std::to_string(block) + ".";
  auto bump = Bump::measure();
  for (const auto& key : file.names()) {
    if (!key.starts_with(prefix)) continue;
    const auto& tensor = file.at(key);
    const auto offset = round_up(bump.offset, std::size_t(256));
    bump.alloc(tensor.bytes);
    result.copies.push_back({tensor.data, offset, tensor.bytes});
    result.offsets.emplace(key.substr(prefix.size()), offset);
    if (key == prefix + "mlp.fc1.weight") {
      expect_tensor(file, key, Dtype::i8, {2 * model::ffn, model::hidden});
      result.codes = offset;
    }
    if (key == prefix + "mlp.fc1.weight_scale") {
      expect_tensor(file, key, Dtype::f32, {2 * model::ffn, 1});
      result.scale = offset;
    }
  }
  if (result.copies.empty() || result.scale == 0) throw std::runtime_error("stream: missing canonical block weights");
  result.bytes = bump.bytes();
  return result;
}

float elapsed(cudaEvent_t begin, cudaEvent_t end) {
  float result = 0;
  CUDA_CHECK(cudaEventElapsedTime(&result, begin, end));
  return result;
}

struct Events {
  std::vector<gpu::Event> owned;
  std::vector<cudaEvent_t> handles;
  explicit Events(int n) {
    for (int i = 0; i < n; ++i) owned.push_back(gpu::Event::create(cudaEventDefault));
    for (const auto& event : owned) handles.push_back(event.get());
  }
};

Json run(const Safetensors& file, const std::vector<float>& input, int rows, int resident,
          int slots, Source source, double margin_gib, int repeat, int compute_repeats, std::size_t cap_bytes) {
  gpu::Stream stream = gpu::Stream::create(true, true);
  std::vector<HostBlock> host;
  std::vector<std::size_t> sizes;
  for (int i = 0; i < model::block_count; ++i) { host.push_back(layout(file, i)); sizes.push_back(host.back().bytes); }
  std::vector<Copy> nonblock_copies;
  auto nonblock_layout = Bump::measure();
  for (const auto& key : file.names()) {
    if (key.starts_with("blocks.")) continue;
    const auto& tensor = file.at(key);
    const auto at = round_up(nonblock_layout.offset, std::size_t(256));
    nonblock_layout.alloc(tensor.bytes);
    nonblock_copies.push_back({tensor.data, at, tensor.bytes});
  }
  const auto nonblock_bytes = nonblock_layout.bytes();
  const auto stride = *std::max_element(sizes.begin(), sizes.end());
  const std::size_t resident_bytes = std::accumulate(sizes.begin(), sizes.begin() + resident, std::size_t(0));
  const auto matrix_bytes = a16::weight_bytes(2 * model::ffn, model::hidden);
  const bool representative = compute_repeats == 0;
  if (representative && resident == 0) throw std::runtime_error("stream: representative block requires resident block0");
  const int compute_rows = representative ? 1 : rows;
  const a16::Plan plan{{compute_rows, 2 * model::ffn, model::hidden, 4096}, linear::compat::workspace_bytes};
  const auto scratch_bytes = a16::scratch_bytes(plan);
  const auto input_bytes = input.size() * sizeof(float);
  const auto output_bytes = std::size_t(compute_rows) * 2 * model::ffn * sizeof(float);
  const auto block_live_bytes = model::dense::scratch_bytes({rows}, kernels::numeric::Policy::normal) + 256;
  const auto modulation_bytes = std::size_t(model::modalities) * 6 * model::hidden * sizeof(float);
  constexpr int k_check_columns = 16;
  const auto compute_bytes = matrix_bytes + scratch_bytes + input_bytes + output_bytes + 8192 +
                            (representative ? input_bytes + modulation_bytes : 0);
  const auto working_bytes = representative ? compute_bytes : std::max(compute_bytes, block_live_bytes + input_bytes);
  const auto fixed_bytes = working_bytes + (representative ? block_live_bytes : 0);
  const std::size_t ring_bytes = resident == model::block_count ? 0 : stride * slots;
  const auto required = fixed_bytes + nonblock_bytes + resident_bytes + ring_bytes;
  std::size_t free = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free, &total));
  const auto available = vram::usable_bytes(0, 0, 0);
  const auto margin = std::size_t(margin_gib * double(std::size_t(1) << 30));
  auto limit = std::min(available, vram::sat_sub(free, margin));
  if (cap_bytes) limit = std::min(limit, cap_bytes);
  const vram::Option option{.fixed_bytes = fixed_bytes + nonblock_bytes + ring_bytes, .allow_graph = false};
  const auto selected = vram::pick(limit, std::span(sizes).first(std::size_t(resident)), {&option, 1}, 13.09, 0);
  if (selected.index < 0 || selected.resident_blocks != resident || required > limit)
    return Json{{"legal", false}, {"required_bytes", required}, {"available_bytes", limit},
                                    {"resident", resident}, {"slots", slots}, {"margin_gib", margin_gib}};
  Arena weights, ring_memory, working, nonblock;
  gpu::StreamSyncGuard drain(stream);
  if (nonblock_bytes) nonblock.resize(nonblock_bytes);
  weights.resize(std::max(resident_bytes, std::size_t(256)));
  if (ring_bytes) ring_memory.resize(ring_bytes);
  working.resize(working_bytes);
  auto bump = Bump::over(working.at(0), working.capacity());
  auto* status = bump.alloc<unsigned>(4);
  auto* x = bump.alloc<float>(input.size());
  auto* y = bump.alloc<float>(std::size_t(compute_rows) * 2 * model::ffn);
  auto* snapshot = bump.alloc(matrix_bytes);
  auto* scratch = bump.alloc(scratch_bytes);
  auto* checks = bump.alloc<float>(std::size_t(model::block_count) * k_check_columns);
  auto* original = representative ? bump.alloc<float>(input.size()) : nullptr;
  auto* modulation = representative ? bump.alloc<float>(modulation_bytes / sizeof(float)) : nullptr;
  CUDA_CHECK(cudaMemcpyAsync(x, input.data(), input_bytes, cudaMemcpyHostToDevice, stream));
  if (original) CUDA_CHECK(cudaMemcpyAsync(original, input.data(), input_bytes, cudaMemcpyHostToDevice, stream));
  std::vector<std::size_t> offsets(resident);
  std::size_t offset = 0;
  gpu::Event initial_begin = gpu::Event::create(cudaEventDefault), initial_end = gpu::Event::create(cudaEventDefault);
  initial_begin.record(stream);
  for (const auto& copy : nonblock_copies)
    CUDA_CHECK(cudaMemcpyAsync(nonblock.at(copy.offset), copy.host, copy.bytes, cudaMemcpyHostToDevice, stream));
  for (int i = 0; i < resident; ++i) {
    offsets[i] = offset;
    for (const auto& copy : host[i].copies)
      CUDA_CHECK(cudaMemcpyAsync(weights.at(offset + copy.offset), copy.host, copy.bytes, cudaMemcpyHostToDevice, stream));
    offset += sizes[i];
  }
  initial_end.record(stream); initial_end.sync();
  std::unique_ptr<model::dense::Block> block;
  if (representative) {
    const auto& offsets0 = host[0].offsets;
    const auto weight = [&](const std::string& stem, int n, int k) {
      const auto bias = offsets0.find(stem + ".bias");
      if (bias != offsets0.end() && file.at("blocks.0." + stem + ".bias").dtype != Dtype::bf16)
        throw std::runtime_error("stream: representative projection bias requires BF16 storage");
      return linear::Weight{weights.at(offsets0.at(stem + ".weight")),
                             reinterpret_cast<float*>(weights.at(offsets0.at(stem + ".weight_scale"))),
                             bias == offsets0.end() ? nullptr : reinterpret_cast<__nv_bfloat16*>(weights.at(bias->second)), n, k};
    };
    model::Block w;
    w.qkv = weight("attn.qkv_proj", 3 * model::heads * model::head_dim, model::hidden);
    w.out = weight("attn.out_proj", model::hidden, model::heads * model::head_dim);
    w.fc1 = weight("mlp.fc1", 2 * model::ffn, model::hidden);
    w.fc2 = weight("mlp.fc2", model::hidden, model::ffn);
    w.norm1 = reinterpret_cast<__nv_bfloat16*>(weights.at(offsets0.at("norm1.weight")));
    w.norm2 = reinterpret_cast<__nv_bfloat16*>(weights.at(offsets0.at("norm2.weight")));
    w.q_norm = reinterpret_cast<__nv_bfloat16*>(weights.at(offsets0.at("attn.q_norm.weight")));
    w.k_norm = reinterpret_cast<__nv_bfloat16*>(weights.at(offsets0.at("attn.k_norm.weight")));
    const auto table = read_as<float>(file, "blocks.0.adaln_proj.linear.bias");
    CUDA_CHECK(cudaMemcpyAsync(modulation, table.data(), modulation_bytes, cudaMemcpyHostToDevice, stream));
    gpu::sync_setup(stream);
    const model::dense::Input in{x, modulation, {nullptr, nullptr, 0, model::modalities, 6 * model::hidden}, nullptr, 1, 1, 1};
    block = std::make_unique<model::dense::Block>(model::dense::Shape{rows}, w, gpu::BlockPolicy{},
                                                  kernels::numeric::Policy::normal, in, 0, stream);
  }
  const int count = model::block_count - resident;
  const auto source_begin = std::chrono::steady_clock::now();
  std::unique_ptr<Pinned> tail;
  if (source == Source::pinned && count) {
    tail = std::make_unique<Pinned>(std::size_t(count) * stride);
    if (!tail->is_pinned()) throw std::runtime_error("stream: requested pinned source exceeds host pin budget");
    for (int i = resident; i < model::block_count; ++i)
      for (const auto& copy : host[i].copies)
        std::memcpy(tail->data() + std::size_t(i - resident) * stride + copy.offset, copy.host, copy.bytes);
  }
  Pieces pieces; pieces.slot_bytes = stride;
  for (int i = resident; i < model::block_count; ++i) {
    auto copies = host[i].copies;
    if (tail) for (auto& copy : copies) copy.host = tail->data() + std::size_t(i - resident) * stride + copy.offset;
    if (source == Source::staged) for (auto& copy : copies) copy.file = file.slice(copy.host, copy.bytes).file;
    pieces.copies.push_back(std::move(copies));
  }
  std::unique_ptr<PinnedUploader> uploader;
  if (source == Source::staged && count) {
    uploader = std::make_unique<PinnedUploader>();
    std::vector<DevCopy> warm;
    for (const auto& copy : pieces.copies.front())
      warm.push_back({ring_memory.at(copy.offset), file.slice(copy.host, copy.bytes)});
    uploader->upload_batch(warm, stream);
    gpu::sync_setup(stream);
    if (!uploader->ready()) throw std::runtime_error("stream: bounded pinned staging unavailable; request pageable source explicitly");
  }
  const double source_prepare_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - source_begin).count();
  const auto consume = [&](int index, std::byte* base) {
    const auto& source_layout = host[index];
    linear::Weight weight{base + source_layout.codes, reinterpret_cast<float*>(base + source_layout.scale), nullptr,
                           2 * model::ffn, model::hidden};
    const a16::Binding binding{std::uint64_t(index + 1), 1, 0, stream};
    const auto prepared = a16::prepare(weight, binding, snapshot, matrix_bytes);
    if (original) CUDA_CHECK(cudaMemcpyAsync(x, original, input_bytes, cudaMemcpyDeviceToDevice, stream));
    for (int iteration = 0; iteration < std::max(1, compute_repeats); ++iteration)
      a16::multiply(plan, prepared, binding, x, y, status, scratch, scratch_bytes);
    norm::f32::accumulate(status + 1, status, stream);
    for (int column = 0; column < k_check_columns; ++column) {
      const int at = column * (2 * model::ffn - 1) / (k_check_columns - 1);
      CUDA_CHECK(cudaMemcpyAsync(checks + std::size_t(index) * k_check_columns + column, y + at, sizeof(float), cudaMemcpyDeviceToDevice, stream));
    }
    if (block) block->run(1, 1, 1);
  };
  CUDA_CHECK(cudaMemsetAsync(status, 0, 4 * sizeof(unsigned), stream));
  consume(resident ? 0 : resident, resident ? weights.at(0) : [&] {
    for (const auto& copy : host[0].copies)
      CUDA_CHECK(cudaMemcpyAsync(ring_memory.at(copy.offset), copy.host, copy.bytes, cudaMemcpyHostToDevice, stream));
    return ring_memory.at(0);
  }());
  gpu::sync_setup(stream);
  Events copied_begin(count), copied_end(count), before(model::block_count), ready(model::block_count), done(model::block_count);
  Json trials = Json::array();
  std::vector<std::uint32_t> verification;
  for (int turn = 0; turn < repeat; ++turn) {
    CUDA_CHECK(cudaMemsetAsync(status, 0, 4 * sizeof(unsigned), stream));
    if (block) block->reset();
    gpu::Event begin = gpu::Event::create(cudaEventDefault), end = gpu::Event::create(cudaEventDefault);
    const auto wall_begin = std::chrono::steady_clock::now();
    begin.record(stream);
    {
      std::unique_ptr<Ring> ring;
      if (count) ring = std::make_unique<Ring>(pieces, slots, ring_memory.at(0), stream, uploader.get(),
                                               Ring::Trace{copied_begin.handles, copied_end.handles});
      if (ring) ring->prefetch();
      for (int i = 0; i < model::block_count; ++i) {
        before.owned[i].record(stream);
        Ring::Guard lease;
        std::byte* base = nullptr;
        if (i < resident) base = weights.at(offsets[i]);
        else {
          lease = ring->lease(i - resident);
          base = ring_memory.at(std::size_t((i - resident) % slots) * stride);
          if (base != lease.ptr) throw std::runtime_error("stream: inconsistent Ring binding");
        }
        ready.owned[i].record(stream);
        consume(i, base);
        done.owned[i].record(stream);
      }
      end.record(stream); end.sync();
    }
    const auto wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall_begin).count();
    unsigned result[4]{};
    CUDA_CHECK(cudaMemcpy(result, status, sizeof(result), cudaMemcpyDeviceToHost));
    std::vector<float> checked(std::size_t(model::block_count) * k_check_columns);
    CUDA_CHECK(cudaMemcpy(checked.data(), checks, checked.size() * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<std::uint32_t> bits(checked.size());
    std::memcpy(bits.data(), checked.data(), checked.size() * sizeof(float));
    if (!verification.empty() && bits != verification) throw std::runtime_error("stream: repeated consumed-weight output changed");
    verification = std::move(bits);
    if (block && !block->finish().ok()) throw std::runtime_error("stream: representative block numeric failure");
    Json timeline = Json::array();
    double copy_ms = 0, wait_ms = 0, compute_ms = 0;
    for (int i = 0; i < model::block_count; ++i) {
      const double wait = elapsed(before.handles[i], ready.handles[i]);
      const double compute = elapsed(ready.handles[i], done.handles[i]);
      Json row{{"block", i}, {"wait_ms", wait}, {"compute_ms", compute},
               {"ready_ms", elapsed(begin, ready.handles[i])}, {"done_ms", elapsed(begin, done.handles[i])}};
      if (i >= resident) {
        row["copy_begin_ms"] = elapsed(begin, copied_begin.handles[i - resident]);
        row["copy_end_ms"] = elapsed(begin, copied_end.handles[i - resident]);
        row["copy_ms"] = elapsed(copied_begin.handles[i - resident], copied_end.handles[i - resident]);
        copy_ms += row["copy_ms"].get<double>(); wait_ms += wait;
      }
      compute_ms += compute; timeline.push_back(row);
    }
    trials.push_back(Json{{"event_ms", elapsed(begin, end)}, {"wall_ms", wall_ms}, {"copy_ms", copy_ms},
                         {"wait_ms", wait_ms}, {"compute_ms", compute_ms}, {"status", result[1]}, {"timeline", timeline}});
  }
  CUDA_CHECK(cudaMemGetInfo(&free, &total));
  return Json{{"legal", true}, {"resident", resident}, {"slots", slots}, {"pinned", source == Source::pinned},
              {"source_mode", int(source)}, {"margin_gib", margin_gib},
              {"required_bytes", required}, {"working_bytes", fixed_bytes}, {"resident_bytes", resident_bytes},
              {"nonblock_bytes", nonblock_bytes},
              {"ring_bytes", ring_bytes}, {"source_pinned_bytes", tail ? tail->pinned_bytes() : 0},
              {"process_pinned_bytes", Pinned::total_pinned_bytes()}, {"free_live_bytes", free}, {"total_bytes", total},
              {"available_bytes", limit}, {"source_prepare_ms", source_prepare_ms}, {"staging_ready", uploader ? uploader->ready() : false},
              {"initial_upload_ms", elapsed(initial_begin, initial_end)}, {"verification_bits", verification},
              {"verification_scope", "first row 16 evenly spaced FC1 output columns per each actual block; full K; bit exact across repeats"}, {"trials", trials}};
}

}

int main(int argc, char** argv) {
  try {
    if (argc != 10 && argc != 11) throw std::runtime_error("usage: stream MODEL INPUT_F32 ROWS RESIDENT SLOTS PINNED MARGIN_GIB REPEAT COMPUTE_REPEATS [CAP_GIB]");
    const int rows = std::stoi(argv[3]), resident = std::stoi(argv[4]), slots = std::stoi(argv[5]);
    const int repeat = std::stoi(argv[8]), compute_repeats = std::stoi(argv[9]), source_mode = std::stoi(argv[6]);
    if (rows <= 0 || rows > 100000 || resident < 0 || resident > model::block_count || slots < 1 || slots > 4 || repeat < 1 ||
        repeat > 10 || compute_repeats < 0 || compute_repeats > 8 || source_mode < 0 || source_mode > 2)
      throw std::runtime_error("stream: invalid bounded request");
    const double margin = std::stod(argv[7]), cap_gib = argc == 11 ? std::stod(argv[10]) : 0;
    if (!std::isfinite(margin) || margin < .5 || margin > 4 || !std::isfinite(cap_gib) || cap_gib < 0 || cap_gib > 128)
      throw std::runtime_error("stream: invalid margin or budget cap");
    const auto cap = std::size_t(cap_gib * double(std::size_t(1) << 30));
    const Safetensors file(argv[1]);
    std::vector<float> input(std::size_t(rows) * model::hidden);
    std::ifstream source(argv[2], std::ios::binary);
    source.read(reinterpret_cast<char*>(input.data()), std::streamsize(input.size() * sizeof(float)));
    if (!source || source.gcount() != std::streamsize(input.size() * sizeof(float))) throw std::runtime_error("stream: incomplete fixed activation");
    auto result = run(file, input, rows, resident, slots, static_cast<Source>(source_mode), margin, repeat, compute_repeats, cap);
    result["scope"] = compute_repeats ? "all50 real compressed blocks; real L FC1 projection repeated per block, no Attention/full DiT forward; measured Ring DMA dependency proxy" :
                                         "all50 real compressed blocks; each streamed FC1 M1 is consumed before repeating real block0 M=L with reset residual and zero-curve bias; no50-block DiT trajectory";
    result["rows"] = rows; result["compute_repeats"] = compute_repeats;
    std::cout << result.dump() << '\n';
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
