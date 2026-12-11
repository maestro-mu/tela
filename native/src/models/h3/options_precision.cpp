#include "models/h3/options.h"

namespace tela::model {
text_encoder::WeightPrecision resolve_text_precision(const Options& options, bool has_fp4) {
  if (options.has_explicit_text_precision) return options.text_precision;
  std::error_code ec;
  if (!options.text_encoder.empty() && std::filesystem::exists(options.text_encoder, ec) && !ec) {
    std::optional<Safetensors> st;
    try {
      st.emplace(options.text_encoder);
    } catch (const std::exception&) {
      return options.text_precision;
    }
    if (text_encoder::is_nvfp4_checkpoint(*st)) {
      return has_fp4 ? text_encoder::WeightPrecision::nvfp4a8 : text_encoder::WeightPrecision::nvfp4;
    }
    if (text_encoder::is_w4a8_checkpoint(*st)) return text_encoder::WeightPrecision::w4a8;
    if (text_encoder::is_bf16_checkpoint(*st)) return text_encoder::WeightPrecision::bf16;
    return text_encoder::WeightPrecision::int8;
  }
  return options.text_precision;
}


gpu::Profile pick_profile(const gpu::Facts& facts, const Options& options) {
  if (options.vae_decode_precision == vae::DecodePrecision::int4 &&
      !gpu::supported(linear::Format::int4, linear::Path::base, facts)) {
    throw std::runtime_error("vae-video-dec=int4 is unsupported on compute capability " +
                             std::to_string(facts.cc / 10) + "." + std::to_string(facts.cc % 10) +
                             " (s4x4 MMA removed on sm_90+); use --quant vae-video-dec=int8");
  }
  gpu::Overrides overrides = options.overrides;
  if (!overrides.weights) {
    std::error_code ec;
    if (!options.checkpoint.empty() && std::filesystem::is_regular_file(options.checkpoint, ec) && !ec) {
      const Safetensors st(options.checkpoint);
      if (is_self_contained_nvfp4(st)) {
        overrides.weights = linear::Format::nvfp4;
        if (!overrides.linear) overrides.linear = linear::Path::base;
      } else if (is_self_contained_w4a4(st)) {
        overrides.weights = linear::Format::int4;
      }
    }
  }
  return gpu::pick(facts, overrides);
}


}
