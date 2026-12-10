#include "gpu/capability.h"

#include <cstdio>
#include <exception>

int main() {
  try {
    const auto facts = h3::gpu::read(0);
    const auto build = h3::gpu::compiled_backends();
    const auto support = h3::gpu::capability(facts, build);
    std::printf("sm_%d modern_build=%d volta_build=%d bf16_fp32=%d int8_split=%d dense_full_fp32=%d model=%d\n",
                facts.cc, build.modern, build.volta, support.bf16_fp32, support.int8_split, support.dense_full_fp32, support.model);
    std::puts("foundation only; prepared-half full D128 Dense is optional; semantic/prepare, fusion, TE/VAE and model integration pending");
    return support.bf16_fp32 ? 0 : 1;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
