#include "models/qwen3vl/qwen3vl.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <fstream>
#include <stdexcept>

namespace tela::text_encoder {

std::optional<KeyPrefix> detect_key_prefix(const Safetensors& st) {
  if (st.has("model.language_model.layers.0.input_layernorm.weight")) return KeyPrefix::model_language_model;
  if (st.has("model.layers.0.input_layernorm.weight")) return KeyPrefix::model;
  return std::nullopt;
}

namespace {
namespace fs = std::filesystem;
template <class T>
void json_num(const nlohmann::json& j, const char* key, T& dst) {
  if (!j.contains(key)) return;
  if constexpr (std::is_integral_v<T>) {
    if (j[key].is_number_integer()) dst = j[key].get<T>();
  } else {
    if (j[key].is_number()) dst = j[key].get<T>();
  }
}

void apply_rope_json(const nlohmann::json& rs, Config& cfg) {
  if (!rs.is_object()) return;
  json_num(rs, "rope_theta", cfg.rope_theta);
  if (rs.contains("mrope_section") && rs["mrope_section"].is_array() && rs["mrope_section"].size() == 3)
    cfg.mrope_section = {rs["mrope_section"][0].get<int>(), rs["mrope_section"][1].get<int>(),
                         rs["mrope_section"][2].get<int>()};
  if (rs.contains("mrope_interleaved") && rs["mrope_interleaved"].is_boolean()) {
    cfg.mrope_interleaved = rs["mrope_interleaved"].get<bool>();
  } else if ((rs.contains("type") && rs["type"].is_string() && rs["type"].get<std::string>() == "mrope") ||
             (rs.contains("rope_type") && rs["rope_type"].is_string() && rs["rope_type"].get<std::string>() == "mrope")) {
    cfg.mrope_interleaved = false;
  }
}

void apply_config_json(const Safetensors& st, Config& cfg, int q_rows, int kv_rows) {
  std::error_code ec;
  const fs::path base_dir = fs::is_directory(st.path(), ec) ? st.path() : st.path().parent_path();
  const fs::path cfg_json = base_dir / "config.json";
  std::ifstream in(cfg_json, std::ios::binary);
  if (!in) return;
  const nlohmann::json j = nlohmann::json::parse(in);
  if (!j.is_object()) return;

  const nlohmann::json& tc = (j.contains("text_config") && j["text_config"].is_object()) ? j["text_config"] : j;
  json_num(tc, "rms_norm_eps", cfg.rms_eps);
  json_num(tc, "rope_theta", cfg.rope_theta);
  if (tc.contains("rope_scaling")) apply_rope_json(tc["rope_scaling"], cfg);
  if (tc.contains("rope_parameters")) apply_rope_json(tc["rope_parameters"], cfg);

  if (tc.contains("num_attention_heads") && tc["num_attention_heads"].is_number_integer() &&
      tc.contains("hidden_size") && tc["hidden_size"].is_number_integer()) {
    const int j_q_heads = tc["num_attention_heads"].get<int>(), j_hidden = tc["hidden_size"].get<int>();
    int j_head_dim = j_q_heads > 0 ? j_hidden / j_q_heads : 0;
    json_num(tc, "head_dim", j_head_dim);
    if (!cfg.has_qk_norm && j_head_dim > 0) {
      cfg.head_dim = j_head_dim;
      cfg.q_heads = q_rows / cfg.head_dim;
      cfg.kv_heads = kv_rows / cfg.head_dim;
    }
    if (j_hidden != cfg.hidden || j_head_dim != cfg.head_dim || j_q_heads != cfg.q_heads)
      throw std::runtime_error(cfg_json.string() + ": text_config dimensions mismatch safetensors weights");
    int j_kv = cfg.kv_heads;
    json_num(tc, "num_key_value_heads", j_kv);
    if (j_kv != cfg.kv_heads)
      throw std::runtime_error(cfg_json.string() + ": num_key_value_heads mismatch safetensors weights");
  }

  if (cfg.has_vision() && j.contains("vision_config") && j["vision_config"].is_object()) {
    const nlohmann::json& vc = j["vision_config"];
    if (vc.contains("num_heads") && vc["num_heads"].is_number_integer()) {
      cfg.vision_heads = vc["num_heads"].get<int>();
      cfg.vision_head_dim = cfg.vision_heads > 0 ? cfg.vision_hidden / cfg.vision_heads : 0;
    }
    json_num(vc, "patch_size", cfg.patch_size);
    json_num(vc, "spatial_merge_size", cfg.spatial_merge);
    if (vc.contains("deepstack_visual_indexes") && vc["deepstack_visual_indexes"].is_array()) {
      const auto& arr = vc["deepstack_visual_indexes"];
      if (arr.size() > 4) throw std::runtime_error(cfg_json.string() + ": deepstack_visual_indexes exceeds 4");
      cfg.deepstack_blocks = {};
      cfg.deepstack_count = int(arr.size());
      for (std::size_t i = 0; i < arr.size(); ++i) cfg.deepstack_blocks[i] = arr[i].get<int>();
    }
  }
}

void apply_metadata_overrides(const Safetensors& st, Config& cfg) {
  const auto& meta = st.metadata();
  if (const auto it = meta.find("rope_theta"); it != meta.end() && !it->second.empty())
    cfg.rope_theta = std::stof(it->second);
  if (const auto it = meta.find("tela_config"); it != meta.end() && !it->second.empty()) {
    const nlohmann::json j = nlohmann::json::parse(it->second);
    if (j.is_object()) {
      json_num(j, "rms_eps", cfg.rms_eps);
      json_num(j, "rope_theta", cfg.rope_theta);
      apply_rope_json(j, cfg);
    }
  }
}

}

Config Config::load(const Safetensors& st) {
  const auto prefix = detect_key_prefix(st);
  if (!prefix) {
    throw std::runtime_error(st.path().string() +
                             ": not a Qwen-VL checkpoint (missing layer 0 input_layernorm.weight)");
  }

  Config cfg{};
  cfg.key_prefix = *prefix;
  const std::string lm(cfg.lm_root());
  const std::string p0 = lm + "layers.0.";

  while (st.has(lm + "layers." + std::to_string(cfg.layers) + ".input_layernorm.weight")) ++cfg.layers;
  if (cfg.layers <= 0) throw std::runtime_error(st.path().string() + ": no LM layers found");

  const TensorView& emb = st.at(lm + "embed_tokens.weight");
  if (emb.shape.size() != 2) throw std::runtime_error(st.path().string() + ": embed_tokens.weight must be rank 2");
  cfg.vocab = int(emb.shape[0]);
  cfg.hidden = int(emb.shape[1]);
  cfg.has_final_norm = st.has(lm + "norm.weight");
  cfg.has_qk_norm = st.has(p0 + "self_attn.q_norm.weight") && st.has(p0 + "self_attn.k_norm.weight");
  cfg.has_qkv_bias = st.has(p0 + "self_attn.q_proj.bias") || st.has(p0 + "self_attn.qkv_proj.bias");

  if (cfg.has_qk_norm) {
    const TensorView& qn = st.at(p0 + "self_attn.q_norm.weight");
    if (qn.shape.size() != 1) throw std::runtime_error(st.path().string() + ": q_norm.weight must be rank 1");
    cfg.head_dim = int(qn.shape[0]);
  } else {
    cfg.head_dim = k_head_dim;
  }

  int q_rows = 0, kv_rows = 0;
  if (st.has(p0 + "self_attn.q_proj.weight")) {
    q_rows = int(st.at(p0 + "self_attn.q_proj.weight").shape[0]);
    kv_rows = int(st.at(p0 + "self_attn.k_proj.weight").shape[0]);
  } else if (st.has(p0 + "self_attn.qkv_proj.q_weight") || st.has(p0 + "self_attn.qkv_proj.weight")) {
    const bool is_w4 = st.has(p0 + "self_attn.qkv_proj.q_weight");
    const TensorView& qkv = st.at(p0 + (is_w4 ? "self_attn.qkv_proj.q_weight" : "self_attn.qkv_proj.weight"));
    const TensorView& o = st.at(p0 + (is_w4 ? "self_attn.o_proj.q_weight" : "self_attn.o_proj.weight"));
    q_rows = int(o.shape[1]) * (o.dtype == Dtype::u8 ? 2 : 1);
    kv_rows = (int(qkv.shape[0]) - q_rows) / 2;
  } else {
    throw std::runtime_error(st.path().string() + ": missing layer 0 self_attn q_proj/qkv_proj");
  }
  if (cfg.head_dim > 0) {
    cfg.q_heads = q_rows / cfg.head_dim;
    cfg.kv_heads = kv_rows / cfg.head_dim;
  }

  if (st.has(p0 + "mlp.gate_proj.weight")) {
    cfg.ffn = int(st.at(p0 + "mlp.gate_proj.weight").shape[0]);
  } else if (st.has(p0 + "mlp.gate_up_proj.q_weight")) {
    cfg.ffn = int(st.at(p0 + "mlp.gate_up_proj.q_weight").shape[0]) / 2;
  } else if (st.has(p0 + "mlp.gate_up_proj.weight")) {
    cfg.ffn = int(st.at(p0 + "mlp.gate_up_proj.weight").shape[0]) / 2;
  } else {
    throw std::runtime_error(st.path().string() + ": missing layer 0 mlp gate_proj/gate_up_proj");
  }

  if (!cfg.has_qk_norm && cfg.has_qkv_bias) {
    cfg.rope_theta = 1e6f;
    cfg.mrope_section = {16, 24, 24};
    cfg.mrope_interleaved = false;
    cfg.rms_eps = 1e-6f;
  } else {
    cfg.rope_theta = 5e6f;
    cfg.mrope_section = {24, 20, 20};
    cfg.mrope_interleaved = true;
    cfg.rms_eps = 1e-6f;
  }

  cfg.visual_under_model = st.has("model.visual.patch_embed.proj.weight");
  const std::string vis(cfg.visual_root());
  if (st.has(vis + "patch_embed.proj.weight") && st.has(vis + "blocks.0.mlp.linear_fc1.weight")) {
    const TensorView& pv = st.at(vis + "patch_embed.proj.weight");
    if (pv.shape.size() == 5) {
      cfg.vision_hidden = int(pv.shape[0]);
      cfg.temporal_patch = int(pv.shape[2]);
      cfg.patch_size = int(pv.shape[3]);
      while (st.has(vis + "blocks." + std::to_string(cfg.vision_blocks) + ".attn.qkv.weight")) ++cfg.vision_blocks;
      cfg.vision_ffn = int(st.at(vis + "blocks.0.mlp.linear_fc1.weight").shape[0]);
      if (st.has(vis + "pos_embed.weight")) {
        cfg.pos_grid = int(std::lround(std::sqrt(double(st.at(vis + "pos_embed.weight").shape[0]))));
      }
      if (st.has(vis + "merger.linear_fc1.weight") && cfg.vision_hidden > 0) {
        const int mcols = int(st.at(vis + "merger.linear_fc1.weight").shape[0]);
        if (mcols >= cfg.vision_hidden) {
          cfg.spatial_merge = int(std::lround(std::sqrt(double(mcols) / double(cfg.vision_hidden))));
        }
      }
      while (cfg.deepstack_count < 4 &&
             st.has(vis + "deepstack_merger_list." + std::to_string(cfg.deepstack_count) + ".linear_fc1.weight")) {
        ++cfg.deepstack_count;
      }
      if (cfg.deepstack_count == 3) {
        cfg.deepstack_blocks = (cfg.vision_blocks == 24) ? std::array<int, 4>{5, 11, 17, 0}
                                                         : std::array<int, 4>{8, 16, 24, 0};
      }
      cfg.vision_heads = 16;
      cfg.vision_head_dim = cfg.vision_hidden / cfg.vision_heads;
    }
  }

  apply_config_json(st, cfg, q_rows, kv_rows);
  apply_metadata_overrides(st, cfg);

  if (cfg.hidden <= 0 || (cfg.hidden % 256) != 0)
    throw std::runtime_error("text_encoder: hidden must be a positive multiple of 256, got " +
                             std::to_string(cfg.hidden));
  if (cfg.head_dim != k_head_dim)
    throw std::runtime_error("text_encoder: unsupported head_dim " + std::to_string(cfg.head_dim) +
                             " (expected 128)");
  if (cfg.q_heads <= 0 || cfg.kv_heads <= 0 || (cfg.q_heads % cfg.kv_heads) != 0 ||
      q_rows != cfg.q_dim() || kv_rows != cfg.kv_dim()) {
    throw std::runtime_error("text_encoder: invalid GQA heads " + std::to_string(cfg.q_heads) + "/" +
                             std::to_string(cfg.kv_heads));
  }
  if (cfg.ffn <= 0 || (cfg.ffn % 8) != 0)
    throw std::runtime_error("text_encoder: ffn must be a positive multiple of 8, got " + std::to_string(cfg.ffn));
  if (cfg.mrope_section[0] + cfg.mrope_section[1] + cfg.mrope_section[2] != cfg.head_dim / 2)
    throw std::runtime_error("text_encoder: mrope_section sum must equal head_dim/2 (64)");
  if (cfg.has_vision()) {
    if (cfg.vision_hidden <= 0 || (cfg.vision_hidden % 2) != 0 || cfg.vision_heads <= 0 ||
        (cfg.vision_hidden % cfg.vision_heads) != 0 || cfg.vision_head_dim != cfg.vision_hidden / cfg.vision_heads ||
        (cfg.vision_head_dim % 4) != 0 || cfg.patch_size <= 0 || cfg.temporal_patch <= 0 || cfg.spatial_merge <= 0 ||
        cfg.pos_grid <= 0) {
      throw std::runtime_error("text_encoder: invalid vision tower dimensions");
    }
  }
  return cfg;
}

}
