#include "gpu/capability.h"
#ifdef H3_VOLTA_DENSE
#include "models/h3/dense.h"
#endif

#include <cstdio>
#include <exception>

int main() {
  try {
    const auto facts = h3::gpu::read(0);
    const auto build = h3::gpu::compiled_backends();
    const auto support = h3::gpu::capability(facts, build);
    std::printf("sm_%d modern_build=%d volta_build=%d bf16_fp32=%d int8_split=%d dense_full_fp32=%d dit_block=%d model=%d\n",
                facts.cc, build.modern, build.volta, support.bf16_fp32, support.int8_split, support.dense_full_fp32,
                support.dit_block, support.model);
#ifdef H3_VOLTA_DENSE
    if (support.dit_block)
      std::printf("dit_block_rows1_scratch_bytes=%zu\n", h3::model::dense::scratch_bytes({.rows = 1}, h3::kernels::numeric::Policy::normal));
#endif
    std::puts(support.dit_block ? "limited FP32 Dense CFG1 block target; full model load, Spark/DWD/reuse/window/LoRA/CFG2 and TE/VAE unavailable" :
                                  "foundation only; full model and DiT integration unavailable in this binary");
    return support.bf16_fp32 ? 0 : 1;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
