#pragma once

#include "models/h3/video_vae.h"

namespace tela::vae {

class Fp16Decoder {
 public:
  static void validate_checkpoint(const std::filesystem::path& checkpoint);
  explicit Fp16Decoder(const std::filesystem::path& checkpoint, int device, std::size_t budget_bytes = 0);
  ~Fp16Decoder();
  Fp16Decoder(const Fp16Decoder&) = delete;
  Fp16Decoder& operator=(const Fp16Decoder&) = delete;
  void release_gpu();
  std::size_t scratch_bytes(int t, int h, int w) const;
  std::vector<std::uint8_t> decode(const float* latent, int t, int h, int w, cudaStream_t stream,
                                  std::vector<float>* frames_f32 = nullptr,
                                  const std::atomic<bool>* cancel = nullptr);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}
