#include "models/h3/trajectory.h"
#include <nlohmann/json.hpp>

#include <iostream>
#include <cmath>
#include <limits>

int main(int argc, char** argv) {
  try {
    if (argc < 4 || argc > 11) throw std::runtime_error("usage: tela-volta-trajectory CHECKPOINT FIXTURE OUTPUT [STEPS] [RESIDENT] [MARGIN_GIB] [GRAPH] [TRACE] [SOURCE] [CAP_GIB]");
    tela::model::dense::TrajectoryOptions options;
    if (argc > 4) options.steps = std::stoi(argv[4]);
    if (argc > 5) options.resident = std::stoi(argv[5]);
    if (argc > 6) {
      const auto value = std::stod(argv[6]) * double(std::size_t(1) << 30);
      if (!std::isfinite(value) || value < 0 || value >= double(std::numeric_limits<std::size_t>::max()))
        throw std::runtime_error("invalid VRAM margin");
      options.margin_bytes = std::size_t(value);
    }
    if (argc > 7) options.graph = std::stoi(argv[7]) != 0;
    if (argc > 8) options.trace = std::stoi(argv[8]) != 0;
    if (argc > 9) {
      const auto value = std::stoi(argv[9]);
      if (value < 0 || value > 2) throw std::runtime_error("invalid weight source");
      options.source = static_cast<tela::model::dense::WeightSource>(value);
    }
    if (argc > 10) {
      const auto value = std::stod(argv[10]) * double(std::size_t(1) << 30);
      if (!std::isfinite(value) || value < 0 || value >= double(std::numeric_limits<std::size_t>::max()))
        throw std::runtime_error("invalid VRAM cap");
      options.cap_bytes = std::size_t(value);
    }
    const auto r = tela::model::dense::denoise(argv[1], argv[2], argv[3], options);
    nlohmann::json steps = nlohmann::json::array();
    int index = 0;
    for (const auto& s : r.steps) {
      const auto phase = options.graph ? (index == 0 ? "eager_warm" : index == 1 ? "capture" : "replay") : "eager";
      steps.push_back({{"step", index}, {"phase", phase}, {"embed_ms", s.embed_ms}, {"blocks_ms", s.blocks_ms}, {"head_ms", s.head_ms},
        {"sampler_ms", s.sampler_ms}, {"h2d_ms", s.h2d_ms}, {"video_head_ms", s.video_head_ms}, {"audio_head_ms", s.audio_head_ms}, {"lease_wall_ms", s.lease_wall_ms}, {"wall_ms", s.wall_ms}, {"block_ms", s.block_ms}, {"status", {s.status.linear, s.status.attention, s.status.epilogue, s.status.warnings}}});
      ++index;
    }
    std::cout << nlohmann::json{{"rows", r.rows}, {"text_rows", r.text_rows}, {"audio_rows", r.audio_rows}, {"video_rows", r.video_rows},
      {"forwards", r.forwards}, {"total_steps", r.total_steps}, {"full_trajectory", r.forwards == r.total_steps}, {"pinned_bytes", r.pinned_bytes}, {"blocks", tela::model::block_count}, {"load_ms", r.load_ms}, {"refiner_ms", r.refiner_ms},
      {"weight_upload_ms", r.weight_upload_ms}, {"refiner_event_ms", r.refiner_event_ms}, {"plan_ms", r.plan_ms}, {"wall_ms", r.wall_ms}, {"output_ms", r.output_ms}, {"arena_bytes", r.arena_bytes}, {"scratch_bytes", r.scratch_bytes},
      {"weight_bytes", r.weight_bytes}, {"ring_bytes", r.ring_bytes}, {"free_before", r.free_before}, {"free_peak", r.free_peak},
      {"total_bytes", r.total_bytes}, {"steps", steps}}.dump(2) << '\n';
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
