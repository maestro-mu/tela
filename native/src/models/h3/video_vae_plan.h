#pragma once

#include "models/h3/kernels/video_vae_kernels.h"
#include "core/math.h"

#include <algorithm>
#include <stdexcept>
#include <limits>
#include <utility>

namespace tela::vae {

inline constexpr int k_tile_overlap = 32;
inline constexpr int k_frame_pre_padding = 3;
inline constexpr int k_tokens_chunk_size = 5;
inline constexpr int k_token_overlap = 2;
inline constexpr int k_frame_overlap = 5;
inline constexpr int k_chunk_dec = k_tokens_chunk_size * k_vae_ratio_t;
inline constexpr int k_max_tile_batch = 24, k_ff_tile_slice = 24;

inline std::pair<int, int> decode_temporal_chunks(int z_len) {
  int pseudo = z_len + k_token_drop;
  int pad = (k_tokens_chunk_size - (pseudo % k_tokens_chunk_size)) % k_tokens_chunk_size;
  pseudo += pad;
  int num_chunks = pseudo / k_tokens_chunk_size - 1;
  if (num_chunks < 1) { pad += k_tokens_chunk_size; ++num_chunks; }
  return {pad, num_chunks};
}

inline int decode_temporal_pad_frames(int z_len_padded, int pad_tokens) {
  if (pad_tokens <= 0) return 0;
  const int intra_tail = k_clip_length % k_vae_ratio_t, z_before = z_len_padded - pad_tokens;
  int total = 0;
  for (int k = 0; k < pad_tokens; ++k)
    total += ((z_before + k) % k_tokens_chunk_size == 0) ? intra_tail : k_vae_ratio_t;
  return total;
}

struct ChunkFrames { int t0_lat = 0, t1_lat = 0, part0 = 0, part1 = 0; };

inline ChunkFrames chunk_frames(int ch, int z_t) {
  const int t0 = ch * k_tokens_chunk_size, t1 = std::min(t0 + k_tokens_chunk_size + k_token_overlap, z_t);
  const int cf = std::max(0, t1 - t0) * k_vae_ratio_t;
  auto part = [&](int j) {
    const int f0 = j * k_chunk_dec, f1 = std::min(f0 + k_chunk_dec, cf);
    return std::max(0, f1 - f0 - k_frame_pre_padding);
  };
  return {t0, t1, part(0), part(1)};
}

struct DecodePlan {
  bool single_tile = false, still = false, blend_per_batch = false;
  int t = 0, h_lat = 0, w_lat = 0, H = 0, W = 0;
  Tiles ty, tx;
  int ny = 1, nx = 1, total_tiles = 1, th = 0, tw = 0, th_lat = 0, tw_lat = 0;
  int B_max = 1, ff_slice = 1, tile_groups = 1, pad_tokens = 0, num_chunks = 1, z_t = 0, T_chunk = 0, kept_max = 0;
  int rows_per_tile = 0, total_rows = 0, ff_rows = 0, max_oy = 1, max_ox = 1, attn_batch = 1;
};

inline void check_fp16_decode_shape(int t,int h_lat,int w_lat) {
  if (t <= 0 || h_lat <= 0 || w_lat <= 0) throw std::invalid_argument("vae decoder: invalid latent shape");
  const auto limit = std::numeric_limits<int>::max();
  if (t > limit / k_latent_channels / h_lat || h_lat > limit / k_vae_ratio || w_lat > limit / k_vae_ratio ||
      std::int64_t(h_lat) * w_lat > limit / k_rgb_channels / k_vae_ratio / k_vae_ratio / k_clip_length ||
      std::int64_t(t) * h_lat * w_lat > limit / k_latent_channels)
    throw std::invalid_argument("vae decoder: latent shape exceeds bounded indexing");
}

inline DecodePlan make_decode_plan(int t, int h_lat, int w_lat, bool single_tile = false,
                            int tile_batch_max = k_max_tile_batch, int ff_slice_max = k_ff_tile_slice,
                            bool blend_per_batch = false, int tile_overlap = k_tile_overlap, std::size_t l2_bytes = 0) {
  if (t <= 0 || h_lat <= 0 || w_lat <= 0) throw std::invalid_argument("vae decoder: invalid latent shape");
  DecodePlan p;
  p.single_tile = single_tile;
  p.blend_per_batch = !single_tile && blend_per_batch;
  p.t = t;
  p.h_lat = h_lat;
  p.w_lat = w_lat;
  p.H = h_lat * k_vae_ratio;
  p.W = w_lat * k_vae_ratio;
  if (single_tile) {
    p.th = p.H;
    p.tw = p.W;
    p.th_lat = h_lat;
    p.tw_lat = w_lat;
    p.z_t = t;
    p.T_chunk = t;
  } else {
    p.ty = split_tiles(p.H, tile_overlap, k_tile_size, k_vae_ratio);
    p.tx = split_tiles(p.W, tile_overlap, k_tile_size, k_vae_ratio);
    p.ny = int(p.ty.start.size());
    p.nx = int(p.tx.start.size());
    p.total_tiles = p.ny * p.nx;
    p.th = p.ty.length[0];
    p.tw = p.tx.length[0];
    p.th_lat = p.th / k_vae_ratio;
    p.tw_lat = p.tw / k_vae_ratio;
    p.B_max = std::min({std::max(1, tile_batch_max), k_max_tile_batch, p.total_tiles});
    p.tile_groups = div_up(p.total_tiles, p.B_max);
    p.still = (t == 1);
    if (p.still) {
      p.z_t = p.T_chunk = k_tokens_chunk_size;
      p.kept_max = 1;
    } else {
      const auto [pad, chunks] = decode_temporal_chunks(t);
      p.pad_tokens = pad;
      p.num_chunks = chunks;
      p.z_t = t + pad;
      p.T_chunk = std::min(p.z_t, k_tokens_chunk_size + k_token_overlap);
      p.kept_max = k_clip_length + k_frame_overlap;
    }
    p.max_oy = p.ty.overlap.empty() ? 1 : *std::max_element(p.ty.overlap.begin(), p.ty.overlap.end());
    p.max_ox = p.tx.overlap.empty() ? 1 : *std::max_element(p.tx.overlap.begin(), p.tx.overlap.end());
  }
  p.rows_per_tile = p.T_chunk * p.th_lat * p.tw_lat + k_dec_suffix_tokens;
  p.total_rows = p.B_max * p.rows_per_tile;
  p.ff_slice = std::min(std::max(1, ff_slice_max), p.B_max);
  p.ff_rows = p.ff_slice * p.rows_per_tile;
  p.attn_batch = l2_bytes >= (std::size_t(32) << 20) ? std::min(4, p.B_max) : p.B_max;
  return p;
}

inline int decode_frame_count(int latent_t) {
  if (latent_t <= 0) throw std::invalid_argument("vae decoder: latent_t must be positive");
  if (latent_t == 1) return 1;
  const auto [pad, num_chunks] = decode_temporal_chunks(latent_t);
  const int z_len = latent_t + pad;
  int total = 0, final_overlap = 0;
  for (int ch = 0; ch < num_chunks; ++ch) {
    const ChunkFrames cf = chunk_frames(ch, z_len);
    total += cf.part0;
    final_overlap = cf.part1;
  }
  return total + final_overlap - decode_temporal_pad_frames(z_len, pad);
}


}
