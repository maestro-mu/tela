#pragma once

#include "gpu/profile.h"

#include <span>

namespace h3::gpu {

struct Build {
  bool modern = false;
  bool volta = false;
  std::span<const int> cubins;
  int ptx = 0;
  std::span<const int> exact;
  std::span<const int> family;
  bool volta_dense = false;
};

struct Capability {
  bool bf16_fp32 = false;
  bool int8_split = false;
  bool model = false;
  bool dense_full_fp32 = false;
};

Build compiled_backends() noexcept;
Capability capability(const Facts& facts, Build build) noexcept;
void require_model(const Facts& facts, Build build);
Profile pick(const Facts& facts, const Overrides& overrides, Build build);

}
