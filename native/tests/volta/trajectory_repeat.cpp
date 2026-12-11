#include "check.h"
#include "core/safetensors.h"
#include "models/h3/trajectory.h"

#include <iostream>

using namespace tela;
namespace dense = model::dense;

int main(int argc, char** argv) {
  if (argc != 4) return 2;
  return check::run("volta_trajectory_repeat", [&] {
    const std::filesystem::path checkpoint = argv[1], fixture = argv[2], root = argv[3];
    dense::TrajectoryOptions options;
    options.graph = true;
    const auto first = dense::denoise(checkpoint, fixture, root / "graph", options);
    std::size_t free_first = 0, free_second = 0, total = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_first, &total));
    const auto pins = Pinned::total_pinned_bytes();
    options.graph = false; options.resident = 47;
    const auto second = dense::denoise(checkpoint, fixture, root / "stream", options);
    CUDA_CHECK(cudaMemGetInfo(&free_second, &total));
    check::require(first.forwards == first.total_steps && second.forwards == second.total_steps && first.forwards == second.forwards,
                   "both complete trajectories execute every requested step");
    for (const std::string name : {"video", "audio"})
      check::require(read_as<float>(Safetensors(root / "graph" / (name + ".safetensors")), "latent") ==
                     read_as<float>(Safetensors(root / "stream" / (name + ".safetensors")), "latent"),
                     "full repeated resident graph and streaming eager latents are bit exact");
    std::cout << "forwards=" << first.forwards << "+" << second.forwards << " free_first=" << free_first << " free_second=" << free_second
              << " pins_first=" << pins << " pins_second=" << Pinned::total_pinned_bytes() << " graph_ms=" << first.wall_ms
              << " stream_ms=" << second.wall_ms << std::endl;
    check::require(free_first == free_second && pins == Pinned::total_pinned_bytes() && pins == 0,
                   "full-step repeat releases all task VRAM and host pins across graph/residency transition");
  });
}
