#include "engine/engine_internal.h"
#include "models/h3/pipeline.h"
#include "models/h3/refmod.h"

namespace tela::engine {

bool codec_gazer_available() { return false; }
std::optional<float> parse_refmod_retention(std::string_view text) { return refmod::parse_retention_preset(text); }
RefModSummary build_refmod(const RefModBuild&) {
  throw std::runtime_error("Volta native: RefMod build is not supported");
}

namespace detail {
std::span<const Family> builtin_families() {
  static const Family families[]{models::h3::family()};
  return families;
}
bool try_quantize_encoder(const Options&,const std::filesystem::path&,cudaStream_t,tela_progress_fn,void*) {
  throw std::runtime_error("Volta native: quantization export is not supported");
}
}

}
