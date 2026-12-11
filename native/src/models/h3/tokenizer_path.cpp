#include "models/h3/stages.h"
#include "core/os.h"
#include "core/parse.h"

namespace tela::engine {
namespace fs = std::filesystem;
namespace {
bool is_tokenizer_dir(const fs::path& dir) {
  std::error_code ec;
  return !dir.empty() && fs::is_directory(dir, ec) && fs::is_regular_file(dir / "vocab.json", ec);
}

}

fs::path find_tokenizer(const CodecPaths& paths) {
  if (!paths.tokenizer.empty()) {
    if (!is_tokenizer_dir(paths.tokenizer))
      throw std::runtime_error("tokenizer not found (missing vocab.json): " + paths.tokenizer.string());
    return paths.tokenizer;
  }

  std::vector<fs::path> candidates;
  if (const fs::path dir = os::executable_dir(); !dir.empty()) {
    for (const char* rel : {"assets/qwen2-tokenizer", "../assets/qwen2-tokenizer",
                            "../../assets/qwen2-tokenizer", "../../../assets/qwen2-tokenizer"})
      candidates.push_back(dir / rel);
  }
  const auto roots = parse::model_search_roots(paths.has_explicit_models ? paths.models : fs::path{});
  for (const parse::ModelRoot& rt : roots)
    candidates.push_back(rt.dir / "text_encoders" / "qwen2-tokenizer");
  if (!paths.has_explicit_models && !paths.models.empty())
    candidates.push_back(paths.models / "text_encoders" / "qwen2-tokenizer");
#ifdef TELA_ASSETS_DIR
  candidates.push_back(parse::path_from_utf8(TELA_ASSETS_DIR) / "qwen2-tokenizer");
#endif
  for (const fs::path& candidate : candidates)
    if (is_tokenizer_dir(candidate)) return candidate;
  throw std::runtime_error("tokenizer not found: pass --tokenizer <dir> pointing to qwen2-tokenizer");
}

}
