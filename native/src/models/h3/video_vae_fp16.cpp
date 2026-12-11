#include "models/h3/video_vae_fp16.h"
#include "models/h3/video_vae_plan.h"
#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/duty.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "kernels/attn/compat.h"
#include "kernels/linear/blas.h"
#include "kernels/norm/f32.h"
#include "models/common/vram.h"
#include "nn/ctx.h"
#include "nn/norm.h"

#include <array>
#include <cmath>
#include <cstring>
#include <string>

namespace tela::vae {
namespace {

struct Projection {
  __half *weight = nullptr, *bias = nullptr;
  int rows = 0, cols = 0;
};

struct HalfBlock {
  Projection qkv, out, up, down;
};

Projection projection(Bump& b, int rows, int cols) {
  return {b.alloc<__half>(std::size_t(rows) * cols), b.alloc<__half>(rows), rows, cols};
}

struct Weights {
  StaticWeights fixed;
  float *mean = nullptr, *std = nullptr;
  std::array<HalfBlock, k_dec_layers> blocks;
};

Weights carve_weights(Bump& b) {
  Weights w;
  carve_vit_static(b, w.fixed, {k_dec_layers, k_dec_dim, k_dec_reg_tokens, k_dec_proj_out_dim});
  w.mean = b.alloc<float>(k_latent_channels);
  w.std = b.alloc<float>(k_latent_channels);
  for (auto& block : w.blocks)
    block = {projection(b, k_dec_qkv_dim, k_dec_dim), projection(b, k_dec_dim, k_dec_dim),
             projection(b, k_dec_ff_w1_dim, k_dec_dim), projection(b, k_dec_dim, k_dec_ff_dim)};
  return w;
}

template<class T>
void upload(PinnedUploader* uploader, const Safetensors& st, const std::string& name, T* to,
            std::initializer_list<std::int64_t> shape, cudaStream_t stream) {
  const auto& v = expect_float(st, name, shape);
  if (!uploader) return;
  constexpr Dtype dtype = std::is_same_v<T, float> ? Dtype::f32 : Dtype::f16;
  if (v.dtype == dtype) uploader->upload(to, st.slice(v), stream);
  else {
    std::size_t count = 1;
    for (const auto dim : v.shape) count *= std::size_t(dim);
    std::vector<T> values(count);
    read_into(st, name, values.data(), values.size());
    uploader->upload(to, values.data(), values.size() * sizeof(T), stream);
    uploader->drain();
  }
}

float* offset_pointer(float* value,std::size_t offset) { return value ? value+offset : nullptr; }

void visit_weights(const Safetensors& st,const Weights& w,PinnedUploader* uploader,cudaStream_t stream) {
  const auto& sw = w.fixed;
  upload(uploader, st, "latents_mean", w.mean, {k_latent_channels}, stream);
  upload(uploader, st, "latents_std", w.std, {k_latent_channels}, stream);
  upload(uploader, st, "post_quant_conv.weight", sw.post_q_w, {k_latent_channels,k_latent_channels,1,1,1}, stream);
  upload(uploader, st, "post_quant_conv.bias", sw.post_q_b, {k_latent_channels}, stream);
  expect_float(st,"decoder.x_embedder.weight",{k_dec_dim,k_latent_channels});
  if (uploader) {
    std::vector<float> embed(std::size_t(k_dec_dim) * k_latent_channels), transposed(embed.size());
    read_into(st, "decoder.x_embedder.weight", embed.data(), embed.size());
    for (int r = 0; r < k_dec_dim; ++r)
      for (int col = 0; col < k_latent_channels; ++col)
        transposed[std::size_t(col) * k_dec_dim + r] = embed[std::size_t(r) * k_latent_channels + col];
    uploader->upload(sw.x_emb_w, transposed.data(), transposed.size() * sizeof(float), stream);
  }
  upload(uploader, st, "decoder.x_embedder.bias", sw.x_emb_b, {k_dec_dim}, stream);
  upload(uploader, st, "decoder.register_tokens", sw.reg_tokens, {1,k_dec_reg_tokens,k_dec_dim}, stream);
  upload(uploader, st, "decoder.norm_out.weight", sw.norm_out_w, {k_dec_dim}, stream);
  upload(uploader, st, "decoder.norm_out.bias", sw.norm_out_b, {k_dec_dim}, stream);
  upload(uploader, st, "decoder.proj_out.weight", sw.proj_out_w, {k_dec_proj_out_dim,k_dec_dim}, stream);
  upload(uploader, st, "decoder.proj_out.bias", sw.proj_out_b, {k_dec_proj_out_dim}, stream);
  for (int l = 0; l < k_dec_layers; ++l) {
    const auto prefix = "decoder.transformer_blocks." + std::to_string(l);
    const auto offset = std::size_t(l) * k_dec_dim;
    upload(uploader, st, prefix + ".norm1.weight", offset_pointer(sw.norm1,offset), {k_dec_dim}, stream);
    upload(uploader, st, prefix + ".norm2.weight", offset_pointer(sw.norm2,offset), {k_dec_dim}, stream);
    upload(uploader, st, prefix + ".scale1", offset_pointer(sw.scale1,offset), {k_dec_dim}, stream);
    upload(uploader, st, prefix + ".scale2", offset_pointer(sw.scale2,offset), {k_dec_dim}, stream);
    const auto& b = w.blocks[l];
    for (const auto& [suffix, projection] : std::array<std::pair<const char*, Projection>,4>{
      {{".attn.to_qkv",b.qkv},{".attn.to_out",b.out},{".ff.w1",b.up},{".ff.w2",b.down}}}) {
      upload(uploader, st, prefix + suffix + ".weight", projection.weight, {projection.rows,projection.cols}, stream);
      upload(uploader, st, prefix + suffix + ".bias", projection.bias, {projection.rows}, stream);
    }
  }
}

void gemm(nn::Ctx& c, const Projection& w, nn::Tensor<const __half> x, nn::Tensor<__half> y, void* workspace) {
  if (!c.is_measuring())
    linear::dense_gemm({.w = w.weight, .x = x.data, .y = y.data, .bias = w.bias,
                       .m = x.rows, .n = w.rows, .k = w.cols, .ab_type = CUDA_R_16F, .cd_type = CUDA_R_16F,
                       .compute = CUBLAS_COMPUTE_32F, .workspace = workspace, .workspace_bytes = k_blas_ws_bytes}, c.stream);
}

void transformer(nn::Ctx& c, const Weights& w, nn::Tensor<__half> x, float2* rope,
                 int batches, int sequence, void* workspace, unsigned* status, const std::atomic<bool>* cancel) {
  namespace ac = attn::compat;
  const ac::Shape shape{sequence, sequence, k_dec_heads, batches, k_dec_heads, k_dec_head_dim, k_dec_head_dim};
  gpu::PaceWindow pace_window;
  for (int index = 0; index < (c.is_measuring() ? 1 : k_dec_layers); ++index) {
    if (cancel && cancel->load(std::memory_order_acquire)) throw std::runtime_error("video decode cancelled");
    const auto& block = w.blocks[index];
    const auto offset = std::size_t(index) * k_dec_dim;
    {
      auto scope = c.scope();
      auto attended = c.alloc<__half>(x.rows, k_dec_dim);
      {
        auto qscope = c.scope();
        auto normalized = nn::RmsNorm<__half, float>{w.fixed.norm1 + offset, k_dec_eps}(c, x);
        auto qkv = c.alloc<__half>(x.rows, k_dec_qkv_dim);
        gemm(c, block.qkv, normalized, qkv, workspace);
        auto lse = c.alloc<float>(batches * k_dec_heads, sequence);
        auto scratch = c.alloc_ws(ac::scratch_bytes(shape, ac::NumericPolicy::normal));
        if (!c.is_measuring()) {
          const ac::SplitRope rotation{rope, k_dec_rope_pairs, k_dec_rope_pairs, std::int64_t(sequence) * k_dec_rope_pairs};
          const ac::Transform transform{{k_dec_eps}, rotation};
          const ac::Raw<__half> raw{
              {qkv.data, k_dec_qkv_dim, 3 * k_dec_head_dim, std::int64_t(sequence) * k_dec_qkv_dim},
              {qkv.data + k_dec_head_dim, k_dec_qkv_dim, 3 * k_dec_head_dim, std::int64_t(sequence) * k_dec_qkv_dim},
              {qkv.data + 2 * k_dec_head_dim, k_dec_qkv_dim, 3 * k_dec_head_dim, std::int64_t(sequence) * k_dec_qkv_dim},
              transform, transform};
          int device = 0;
          CUDA_CHECK(cudaGetDevice(&device));
          const auto plan = ac::plan(shape, {.input = raw,
              .output = ac::View<__half>{attended.data, k_dec_dim, k_dec_head_dim, std::int64_t(sequence) * k_dec_dim},
              .lse = lse.data, .admission = status + index, .scale = 1.f / std::sqrt(float(k_dec_head_dim))}, device, c.stream);
          ac::attend(plan, scratch.data, scratch.bytes, c.stream);
        }
      }
      auto delta = c.alloc<__half>(x.rows, k_dec_dim);
      gemm(c, block.out, attended, delta, workspace);
      if (!c.is_measuring()) launch_scaled_add(x.data, delta.data, w.fixed.scale1 + offset, x.rows, x.cols, c.stream);
    }
    if (!c.is_measuring()) launch_check_fp16(x.data, x.numel(), status + index, c.stream);
    for (int first = 0; first < x.rows; first += 4096) {
      auto scope = c.scope();
      const int rows = std::min(4096, x.rows - first);
      auto normalized = nn::RmsNorm<__half, float>{w.fixed.norm2 + offset, k_dec_eps}(c, x.slice(first, rows));
      auto dual = c.alloc<__half>(rows, k_dec_ff_w1_dim);
      auto gated = c.alloc<__half>(rows, k_dec_ff_dim);
      auto delta = c.alloc<__half>(rows, k_dec_dim);
      gemm(c, block.up, normalized, dual, workspace);
      if (!c.is_measuring()) launch_swiglu_fp16(dual.data, gated.data, rows, k_dec_ff_dim, c.stream);
      gemm(c, block.down, gated, delta, workspace);
      if (!c.is_measuring()) launch_scaled_add(x.row(first), delta.data, w.fixed.scale2 + offset, rows, x.cols, c.stream);
    }
    if (!c.is_measuring()) launch_check_fp16(x.data, x.numel(), status + index, c.stream);
    if (!c.is_measuring()) gpu::pace(c.stream);
  }
}

void tiles(nn::Ctx& c, const Weights& weights, const DecodePlan& p, float* z, int* kept, int kept_count,
           int batches, int time, __half* output, const std::atomic<bool>* cancel) {
  auto scope = c.scope();
  const int patches = time * p.th_lat * p.tw_lat, sequence = patches + k_dec_suffix_tokens;
  auto workspace = c.alloc_ws(k_blas_ws_bytes);
  auto status = c.alloc<unsigned>(k_dec_layers + 1, 1);
  if (!c.is_measuring()) CUDA_CHECK(cudaMemsetAsync(status.data,0,status.bytes(),c.stream));
  auto rope = c.alloc<float2>(batches * sequence, k_dec_rope_pairs);
  auto x = c.alloc<__half>(batches * sequence, k_dec_dim);
  if (!c.is_measuring()) {
    launch_build_rope(batches, time, p.th_lat, p.tw_lat, rope.data, nullptr, c.stream);
    launch_embed_fp16(z, batches, time, p.th_lat, p.tw_lat, weights.fixed, x.data, c.stream);
  }
  transformer(c, weights, x, rope.data, batches, sequence, workspace.data, status.data, cancel);
  auto normalized = c.alloc<__half>(batches * patches, k_dec_dim);
  for (int b = 0; b < batches; ++b)
    nn::LayerNorm<__half, float>{weights.fixed.norm_out_w, weights.fixed.norm_out_b, k_dec_eps}.forward(
        c, x.slice(b * sequence, patches), normalized.slice(b * patches, patches));
  auto projected = c.alloc<float>(batches * patches, k_dec_proj_out_dim);
  if (!c.is_measuring()) {
    linear::dense_gemm({.w = weights.fixed.proj_out_w, .x = normalized.data, .y = projected.data,
        .m = batches * patches, .n = k_dec_proj_out_dim, .k = k_dec_dim,
        .ab_type = CUDA_R_16F, .cd_type = CUDA_R_32F, .compute = CUBLAS_COMPUTE_32F,
        .workspace = workspace.data, .workspace_bytes = workspace.bytes}, c.stream);
    norm::f32::check_finite(projected.data,projected.numel(),status.data+k_dec_layers,c.stream);
    launch_unpatchify_kept(projected.data, weights.fixed.proj_out_b, kept, kept_count, batches,
                           time, p.th_lat, p.tw_lat, output, c.stream);
    launch_check_fp16(output,std::size_t(batches)*kept_count*k_rgb_channels*p.th*p.tw,
                      status.data+k_dec_layers,c.stream);
    std::array<unsigned,k_dec_layers+1> flags{};
    CUDA_CHECK(cudaMemcpyAsync(flags.data(),status.data,status.bytes(),cudaMemcpyDeviceToHost,c.stream));
    gpu::sync_download(c.stream);
    for (const auto flag : flags)
      if (flag) throw std::runtime_error("FP16 video decoder: nonfinite intermediate or attention admission failure");
  }
}

struct Buffers {
  nn::Tensor<__half> canvas, previous, strip_a, strip_b, left, tile;
  nn::Tensor<float> input, z, values;
  nn::Tensor<int> coords, kept;
  nn::Tensor<std::uint8_t> bytes;
};

Buffers carve_decode(nn::Ctx& c, const DecodePlan& p) {
  Buffers b;
  b.canvas = c.alloc<__half>(p.kept_max * k_rgb_channels * p.H,p.W);
  b.previous = c.alloc<__half>(p.kept_max * k_rgb_channels * p.H,p.W);
  b.strip_a = c.alloc<__half>(p.kept_max * k_rgb_channels * p.max_oy,p.W);
  b.strip_b = c.alloc<__half>(p.kept_max * k_rgb_channels * p.max_oy,p.W);
  b.left = c.alloc<__half>(p.kept_max * k_rgb_channels * p.th,p.max_ox);
  b.tile = c.alloc<__half>(p.B_max * p.kept_max * k_rgb_channels * p.th,p.tw);
  b.input = c.alloc<float>(k_latent_channels * p.t * p.h_lat,p.w_lat);
  b.z = c.alloc<float>(p.B_max * k_latent_channels * p.T_chunk * p.th_lat,p.tw_lat);
  b.coords = c.alloc<int>(p.total_tiles,2);
  b.kept = c.alloc<int>(32,1);
  b.bytes = c.alloc<std::uint8_t>(p.kept_max * p.H,p.W * k_rgb_channels);
  b.values = c.alloc<float>(p.kept_max * p.H,p.W * k_rgb_channels);
  return b;
}

}

struct Fp16Decoder::Impl {
  std::filesystem::path checkpoint;
  int device;
  std::size_t budget_bytes = 0;
  Arena weights, scratch;
  Weights binding;
  PinnedUploader uploader{"video_fp16_upload", std::size_t(32) << 20};

  Impl(const std::filesystem::path& path, int dev) : checkpoint(path), device(dev) {}

  void load(cudaStream_t stream) {
    if (weights.capacity()) return;
    const Safetensors st(checkpoint);
    auto measure = Bump::measure();
    carve_weights(measure);
    Arena staged;
    staged.resize(measure.bytes());
    auto bump = Bump::over(staged.at(0), staged.capacity());
    auto w = carve_weights(bump);
    visit_weights(st,w,&uploader,stream);
    uploader.drain();
    gpu::sync_setup(stream);
    weights = std::move(staged);
    binding = w;
  }
};

void Fp16Decoder::validate_checkpoint(const std::filesystem::path& checkpoint) {
  auto measure=Bump::measure();
  visit_weights(Safetensors(checkpoint),carve_weights(measure),nullptr,nullptr);
}

Fp16Decoder::Fp16Decoder(const std::filesystem::path& checkpoint, int device, std::size_t budget_bytes)
    : impl_(nullptr) {
  gpu::DeviceGuard guard(device);
  impl_ = std::make_unique<Impl>(checkpoint, device);
  impl_->budget_bytes = budget_bytes;
}
Fp16Decoder::~Fp16Decoder() {
  int previous = -1;
  const bool switched = cudaGetDevice(&previous) == cudaSuccess && previous != impl_->device;
  if (switched) (void)cudaSetDevice(impl_->device);
  impl_.reset();
  if (switched) (void)cudaSetDevice(previous);
}
void Fp16Decoder::release_gpu() {
  gpu::DeviceGuard guard(impl_->device);
  impl_->weights = {};
  impl_->scratch = {};
  impl_->binding = {};
  impl_->uploader.release_gpu();
}

std::size_t Fp16Decoder::scratch_bytes(int t, int h, int w) const {
  check_fp16_decode_shape(t,h,w);
  const auto p = make_decode_plan(t,h,w,false,4,4,true,64);
  auto c = nn::Ctx::measure();
  carve_decode(c,p);
  tiles(c, {}, p, nullptr, nullptr, p.kept_max, p.B_max,p.T_chunk,nullptr,nullptr);
  return c.total_bytes();
}

std::vector<std::uint8_t> Fp16Decoder::decode(const float* latent, int t, int h, int w, cudaStream_t stream,
                                            std::vector<float>* frames_f32, const std::atomic<bool>* cancel) {
  gpu::DeviceGuard guard(impl_->device);
  int owner = impl_->device;
  if (stream) CUDA_CHECK(cudaStreamGetDevice(stream,&owner));
  if (owner != impl_->device) throw std::runtime_error("FP16 video decoder: stream device mismatch");
  if (!latent) throw std::runtime_error("FP16 video decoder: null latent");
  check_fp16_decode_shape(t,h,w);
  const auto p = make_decode_plan(t,h,w,false,4,4,true,64);
  const auto scratch_bytes = this->scratch_bytes(t,h,w);
  auto weight_plan = Bump::measure();
  carve_weights(weight_plan);
  const auto available = vram::usable_bytes(impl_->device,impl_->weights.capacity()+impl_->scratch.capacity(),impl_->budget_bytes);
  if (weight_plan.bytes()+scratch_bytes > available)
    throw std::runtime_error("FP16 video decoder: weights and scratch exceed usable VRAM");
  impl_->load(stream);
  impl_->scratch.resize(scratch_bytes);
  PinnedUploader::DrainGuard drain(impl_->uploader);
  gpu::StreamSyncGuard sync(stream);
  auto c = nn::Ctx::over(impl_->scratch.at(0), impl_->scratch.capacity(),stream);
  const auto frame_elems = std::size_t(k_rgb_channels) * p.H * p.W;
  const auto buffers = carve_decode(c,p);
  const auto [canvas,previous,strip_a,strip_b,left,tile,input,z,values,coords,kept,bytes] = buffers;
  std::vector<int> xy;
  for (const int y : p.ty.start) for (const int x : p.tx.start) { xy.push_back(y / k_vae_ratio); xy.push_back(x / k_vae_ratio); }
  CUDA_CHECK(cudaMemcpyAsync(coords.data,xy.data(),xy.size() * sizeof(int),cudaMemcpyHostToDevice,stream));
  impl_->uploader.upload(input.data,latent,input.bytes(),stream);
  const int count = decode_frame_count(t);
  std::vector<std::uint8_t> output(std::size_t(count) * frame_elems);
  if (frames_f32) frames_f32->resize(output.size());
  int written = 0, overlap = 0;
  auto emit = [&](const __half* src,int n) {
    n = std::min(n,count-written);
    if (n <= 0) return;
    launch_finalize_frames(src,n,p.H,p.W,bytes.data,frames_f32 ? values.data : nullptr,stream);
    CUDA_CHECK(cudaMemcpyAsync(output.data()+std::size_t(written)*frame_elems,bytes.data,
                               std::size_t(n)*frame_elems,cudaMemcpyDeviceToHost,stream));
    if (frames_f32) CUDA_CHECK(cudaMemcpyAsync(frames_f32->data()+std::size_t(written)*frame_elems,
        values.data,std::size_t(n)*frame_elems*sizeof(float),cudaMemcpyDeviceToHost,stream));
    gpu::sync_download(stream);
    written += n;
  };
  for (int chunk = 0; chunk < p.num_chunks; ++chunk) {
    const auto cf = chunk_frames(chunk,p.z_t);
    const int time = p.still ? p.T_chunk : cf.t1_lat-cf.t0_lat;
    std::vector<int> indices;
    if (p.still) indices.push_back(k_frame_pre_padding);
    else {
      for (int i = 0; i < cf.part0; ++i) indices.push_back(k_frame_pre_padding+i);
      for (int i = 0; i < cf.part1; ++i) indices.push_back(k_chunk_dec+k_frame_pre_padding+i);
    }
    CUDA_CHECK(cudaMemcpyAsync(kept.data,indices.data(),indices.size()*sizeof(int),cudaMemcpyHostToDevice,stream));
    __half *strip = strip_a.data, *new_strip = strip_b.data;
    int out_y = 0, out_x = 0;
    for (int first = 0; first < p.total_tiles; first += p.B_max) {
      const int batches = std::min(p.B_max,p.total_tiles-first);
      launch_denorm_pack_tiles(input.data,impl_->binding.mean,impl_->binding.std,coords.row(first),batches,
          t,p.still ? 0 : cf.t0_lat,time,h,w,p.th_lat,p.tw_lat,z.data,stream);
      tiles(c,impl_->binding,p,z.data,kept.data,int(indices.size()),batches,time,tile.data,cancel);
      blend_tiles_2d(p.ty,p.tx,p.th,p.tw,p.H,p.W,int(indices.size())*k_rgb_channels,
          canvas.data,left.data,strip,new_strip,out_y,out_x,tile.data,first,batches,stream);
    }
    const int part0 = p.still ? 1 : cf.part0, part1 = p.still ? 0 : cf.part1;
    auto* current = canvas.data;
    if (overlap) launch_blend_temporal(previous.data,current,
                                       std::min(overlap,part0),int(frame_elems),stream);
    emit(current,part0);
    overlap = part1;
    if (overlap) CUDA_CHECK(cudaMemcpyAsync(previous.data,current+std::size_t(part0)*frame_elems,
        std::size_t(overlap)*frame_elems*sizeof(__half),cudaMemcpyDeviceToDevice,stream));
  }
  if (overlap) emit(previous.data,overlap);
  gpu::sync_download(stream);
  if (written != count) throw std::runtime_error("FP16 video decoder: incomplete temporal output");
  sync.dismiss();
  return output;
}

}
