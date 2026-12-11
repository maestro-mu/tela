#include "check.h"
#include "models/h3/trajectory.h"
#include "core/safetensors.h"

#include <iostream>

using namespace tela;
namespace dense = model::dense;

int main(int argc, char** argv) {
  if (argc != 4 && argc != 5) return 2;
  return check::run("volta_trajectory_api", [&] {
    const std::filesystem::path checkpoint = argv[1], fixture = argv[2], root = argv[3];
    dense::TrajectoryOptions options;
    options.margin_bytes = std::size_t(1) << 30;
    const auto run = [&](const std::string& name) {
      const auto result = dense::denoise(checkpoint, fixture, root / name, options);
      std::size_t free = 0, total = 0; CUDA_CHECK(cudaMemGetInfo(&free, &total));
      std::cout << name << " free=" << free << " pins=" << Pinned::total_pinned_bytes() << std::endl;
      return result;
    };
    const auto baseline = run("baseline");
    check::require(!check::error_of([&] { run("baseline"); }).empty(), "success destination cannot be reused by a failed attempt");
    check::require(baseline.forwards == 2 && baseline.total_steps == 2, "all 50 blocks execute both safety-fixture steps");
    const auto video = read_as<float>(Safetensors(root / "baseline/video.safetensors"), "latent");
    const auto audio = read_as<float>(Safetensors(root / "baseline/audio.safetensors"), "latent");
    if (argc == 5) {
      const std::filesystem::path expected = argv[4];
      check::require(video == read_as<float>(Safetensors(expected / "video.safetensors"), "latent") &&
                     audio == read_as<float>(Safetensors(expected / "audio.safetensors"), "latent"),
                     "full caller detects changed blocks, sigma, update, projection or modality semantics");
    }
    const auto compare = [&](const std::string& name) {
      check::require(read_as<float>(Safetensors(root / name / "video.safetensors"), "latent") == video &&
                     read_as<float>(Safetensors(root / name / "audio.safetensors"), "latent") == audio,
                     "resident/streaming/graph video and audio are bit exact");
    };
    options.graph = true; run("warm-graph"); compare("warm-graph");
    options.graph = false; options.resident = 47; run("warm-stream"); compare("warm-stream");
    options.resident = 50;
    std::size_t before = 0, after = 0, total = 0;
    CUDA_CHECK(cudaMemGetInfo(&before, &total));
    const auto pins = Pinned::total_pinned_bytes();
    options.on_block = [](int step, int block) { if (step == 0 && block == 2) throw std::runtime_error("injected cancellation after queued work"); };
    check::require(!check::error_of([&] { run("cancel"); }).empty(), "queued-work cancellation propagates");
    check::require(!std::filesystem::exists(root / "cancel/video.safetensors"), "cancelled trajectory has no final latent");
    options.on_block = {};
    options.cap_bytes = 1;
    check::require(!check::error_of([&] { run("budget"); }).empty(), "budget cap refuses full live set before allocation");
    options.cap_bytes = 0;
    run("retry"); compare("retry");
    options.graph = true;
    run("graph"); compare("graph");
    options.graph = false; options.resident = 47;
    run("stream"); compare("stream");
    options.on_block = [](int step, int block) { if (step == 0 && block == 48) throw std::runtime_error("injected streaming cancellation"); };
    check::require(!check::error_of([&] { run("stream-cancel"); }).empty(), "streaming cancellation drains Ring consumer and feeder");
    options.on_block = {};
    run("stream-retry"); compare("stream-retry");
    CUDA_CHECK(cudaMemGetInfo(&after, &total));
    std::cout << "memory before=" << before << " after=" << after << " pins_before=" << pins << " pins_after=" << Pinned::total_pinned_bytes() << '\n';
    check::require(before == after && Pinned::total_pinned_bytes() == pins, "full runner releases arenas, graph and pinned staging after failure/retry");
    std::cout << "resident/stream/graph/cancel/retry/VRAM/pin gates passed\n";
  });
}
