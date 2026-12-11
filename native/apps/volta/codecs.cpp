#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "models/h3/audio_vae.h"
#include "models/h3/video_vae_fp16.h"
#include "models/h3/video_vae_plan.h"

#include <chrono>
#include <cmath>
#include <cstdio>

int main(int argc, char** argv) {
  using namespace tela;
  try {
    if (argc != 6) throw std::runtime_error("usage: tela-volta-codecs video|audio checkpoint latent key output");
    gpu::DeviceGuard device(0);
    gpu::Stream stream = gpu::Stream::create(true, true);
    const Safetensors input(argv[3]);
    const auto& shape = input.at(argv[4]).shape;
    const auto values = read_as<float>(input,argv[4]);
    for (float v : values) if (!std::isfinite(v)) throw std::runtime_error("nonfinite input latent");
    const auto start = std::chrono::steady_clock::now();
    std::vector<float> output;
    std::vector<std::int64_t> output_shape;
    if (std::string_view(argv[1]) == "video") {
      if (shape.size()!=5 || shape[0]!=1 || shape[1]!=vae::k_latent_channels)
        throw std::runtime_error("invalid video latent shape");
      vae::Fp16Decoder decoder(argv[2],0);
      decoder.decode(values.data(),int(shape[2]),int(shape[3]),int(shape[4]),stream,&output);
      output_shape = {vae::decode_frame_count(int(shape[2])),shape[3]*vae::k_vae_ratio,shape[4]*vae::k_vae_ratio,3};
    } else if (std::string_view(argv[1]) == "audio") {
      if (shape.size()!=4 || shape[0]!=1 || shape[1]!=audio_vae::k_channels || shape[2]!=audio_vae::k_streams)
        throw std::runtime_error("invalid audio latent shape");
      const auto decoder = audio_vae::DecoderHostModel::load(argv[2],audio_vae::Math::fp32);
      Arena arena;
      arena.resize(audio_vae::decode_scratch_bytes(*decoder,int(shape[3])));
      output = audio_vae::decode(*decoder,values.data(),int(shape[3]),arena.at(0),stream);
      output_shape = {shape[3]*audio_vae::k_step_samples,audio_vae::k_streams};
    } else throw std::runtime_error("unknown modality");
    for (float v : output) if (!std::isfinite(v)) throw std::runtime_error("nonfinite decoded output");
    const auto ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    const std::pair<std::string,TensorView> tensor{"output",{Dtype::f32,output_shape,
        reinterpret_cast<const std::byte*>(output.data()),output.size()*sizeof(float)}};
    write_safetensors(argv[5],{&tensor,1});
    std::printf("decode_ms=%.6f output_floats=%zu\n",ms,output.size());
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr,"%s\n",error.what());
    return 1;
  }
}
