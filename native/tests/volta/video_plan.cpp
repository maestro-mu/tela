#include "check.h"
#include "models/h3/video_vae_plan.h"
#include "models/h3/video_vae_fp16.h"
#include "models/h3/audio_vae.h"
#include "core/os.h"
#include "core/safetensors.h"

#include <limits>
#include <array>

int main() {
  using namespace tela::vae;
  return check::run("volta_video_plan",[] {
    const auto path=std::filesystem::temp_directory_path()/("tela-codec-schema-"+std::to_string(tela::os::process_id())+".safetensors");
    struct Cleanup { std::filesystem::path path; ~Cleanup() { std::error_code ec;std::filesystem::remove(path,ec); } } cleanup{path};
    const std::vector<std::int8_t> codes(k_latent_channels,1);
    const std::pair<std::string,tela::TensorView> tensor{"latents_mean",{tela::Dtype::i8,{k_latent_channels},reinterpret_cast<const std::byte*>(codes.data()),codes.size()}};
    tela::write_safetensors(path,{&tensor,1});
    check::require(!check::error_of([&]{Fp16Decoder::validate_checkpoint(path);}).empty(),"nonfloating video schema rejected without GPU load");
    check::require(!check::error_of([&]{tela::audio_vae::validate_decoder_checkpoint(path);}).empty(),"wrong audio schema rejected without GPU load");
    for (const auto& [latent,frames]:std::array<std::pair<int,int>,5>{{{1,1},{7,22},{22,73},{37,124},{42,141}}})
      check::require(decode_frame_count(latent)==frames,"stock temporal padding/frame count");
    const auto modern=make_decode_plan(42,72,40);
    const auto stock=make_decode_plan(42,72,40,false,4,4,true,64);
    check::require(modern.total_tiles==15 && stock.total_tiles==18,"modern and stock overlap policies remain distinct");
    check::require(stock.ty.start.front()==0 && stock.tx.start.front()==0 &&
        stock.ty.start.back()+stock.ty.length.back()==1152 && stock.tx.start.back()+stock.tx.length.back()==640,
        "stock tile grid covers first/last pixel");
    check::require(make_decode_plan(1,512,512).kept_max==1,"modern large still plan preserved");
    const auto tiny=make_decode_plan(1,1,1,false,4,4,true,64);
    check::require(tiny.total_tiles==1 && tiny.kept_max==1,"small still shape");
    for (const int value:{0,-1,std::numeric_limits<int>::max()}) {
      check::require(!check::error_of([&]{check_fp16_decode_shape(value,1,1);}).empty(),"invalid temporal bound refused");
      check::require(!check::error_of([&]{check_fp16_decode_shape(1,value,1);}).empty(),"invalid height bound refused");
      check::require(!check::error_of([&]{check_fp16_decode_shape(1,1,value);}).empty(),"invalid width bound refused");
    }
  });
}
