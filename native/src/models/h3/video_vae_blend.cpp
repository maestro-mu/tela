#include "models/h3/kernels/video_vae_kernels.h"

#include <utility>

namespace tela::vae {

void blend_tiles_2d(const Tiles& ty, const Tiles& tx, int th, int tw, int H, int W, int fc,
                    __half* canvas, __half* left, __half*& strip, __half*& new_strip,
                    int& out_y, int& out_x, __half* tiles_px, int first_tile, int batch_tiles,
                    cudaStream_t stream) {
  const int ny = int(ty.start.size()), nx = int(tx.start.size());
  const std::size_t tile_elems = std::size_t(fc) * th * tw;
  for (int bi = 0; bi < batch_tiles; ++bi) {
    const int t_idx = first_tile + bi, i = t_idx / nx, j = t_idx % nx;
    if (j == 0) out_x = 0;
    const int oy_prev = i > 0 ? ty.overlap[i - 1] : 0, oy_next = i < ny - 1 ? ty.overlap[i] : 0;
    const int ox_prev = j > 0 ? tx.overlap[j - 1] : 0, ox_next = j < nx - 1 ? tx.overlap[j] : 0;
    const int keep_h = th - oy_next, keep_w = tw - ox_next;
    __half* tile = tiles_px + std::size_t(bi) * tile_elems;
    if (i > 0) launch_blend_strip_y(strip, tile, fc, th, tw, oy_prev, W, tx.start[j], stream);
    if (j > 0) launch_blend_left_x(left, tile, fc, th, tw, ox_prev, stream);
    if (j < nx - 1) launch_copy_rect(tile, th, tw, 0, keep_w, left, th, ox_next, 0, 0, fc, th, ox_next, stream);
    if (i < ny - 1)
      launch_copy_rect(tile, th, tw, keep_h, 0, new_strip, oy_next, W, 0, out_x, fc, oy_next, keep_w, stream);
    launch_copy_rect(tile, th, tw, 0, 0, canvas, H, W, out_y, out_x, fc, keep_h, keep_w, stream);
    out_x += keep_w;
    if (j == nx - 1) { std::swap(strip, new_strip); out_y += keep_h; }
  }
}

}
