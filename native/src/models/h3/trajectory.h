#pragma once

#include "models/h3/dense.h"

#include <filesystem>

namespace h3::model::dense {

enum class WeightSource { pageable, pinned, staged };

struct TrajectoryOptions {
  int resident = block_count, steps = 0, chunk_rows = mlp_rows, slots = 2;
  std::size_t margin_bytes = std::size_t(1) << 30, cap_bytes = 0;
  bool graph = false, trace = false;
  WeightSource source = WeightSource::staged;
  std::function<void(int, int)> on_block;
  kernels::numeric::Policy policy = kernels::numeric::Policy::normal;
};

struct StepTime {
  double embed_ms = 0, blocks_ms = 0, head_ms = 0, sampler_ms = 0, wall_ms = 0;
  double h2d_ms = 0, lease_wall_ms = 0, video_head_ms = 0, audio_head_ms = 0;
  Status status;
  std::array<double, block_count> block_ms{};
};

struct TrajectoryResult {
  int rows = 0, text_rows = 0, video_rows = 0, audio_rows = 0, forwards = 0, total_steps = 0;
  std::size_t arena_bytes = 0, scratch_bytes = 0, weight_bytes = 0, ring_bytes = 0;
  std::size_t free_before = 0, free_peak = 0, total_bytes = 0, pinned_bytes = 0;
  double load_ms = 0, weight_upload_ms = 0, refiner_ms = 0, refiner_event_ms = 0, plan_ms = 0, wall_ms = 0, output_ms = 0;
  std::vector<StepTime> steps;
};

TrajectoryResult denoise(const std::filesystem::path& checkpoint, const std::filesystem::path& fixture,
                         const std::filesystem::path& output, TrajectoryOptions options = {});

}
