#include "models/h3/prompt_format.h"

namespace tela::model::prompt_format {

text_encoder::Batch encode(text_encoder::Encoder& encoder, std::span<const text_encoder::Picture> sheets,
                           std::span<const text_encoder::Clip> clips, std::optional<text_encoder::Prefix> cached,
                           cudaStream_t stream, bool save_prefix, std::string_view picture_label) {
  const text_encoder::Tokenizer& tok = text_encoder::tokenizer(encoder);
  const text_encoder::Config& cfg = text_encoder::config(encoder);
  const text_encoder::Tokens head =
      sheets.empty() ? text_encoder::Tokens{} : format_sheets(tok, sheets, cfg, picture_label);
  std::vector<text_encoder::Tokens> clip_tokens;
  clip_tokens.reserve(clips.size());
  for (const text_encoder::Clip& clip : clips) {
    clip_tokens.push_back(format_clip(tok, clip, cfg, int(head.ids.size()), head.next));
  }
  return text_encoder::encode(encoder, head, sheets, clip_tokens, clips, std::move(cached), stream, save_prefix);
}

text_encoder::Batch encode(text_encoder::Encoder& encoder, const text_encoder::Picture& sheet,
                           std::span<const text_encoder::Clip> clips, std::optional<text_encoder::Prefix> cached,
                           cudaStream_t stream, bool save_prefix, std::string_view picture_label) {
  return encode(encoder, std::span(&sheet, 1), clips, std::move(cached), stream, save_prefix, picture_label);
}

}
