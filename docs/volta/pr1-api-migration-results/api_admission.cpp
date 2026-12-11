#include "tela/engine.h"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <cstdio>

void require(bool value,const char* message) {
  if (!value) throw std::runtime_error(message);
}

void empty_audio(tela_engine* engine) {
  float sentinel=0;
  const float* data=&sentinel;
  std::size_t count=1;
  int shape[4]={1,1,1,1},rank=1;
  require(tela_get_audio_latent(engine,&data,&count,shape,&rank)==0 && !data && !count && !rank &&
      std::all_of(std::begin(shape),std::end(shape),[](int n) { return n==0; }),"empty audio latent contract");
  require(tela_get_audio_latent(engine,&data,nullptr,nullptr,nullptr)==0 && !data,"optional getter outputs");
}

int main(int argc,char** argv) {
  if (argc!=4) return 2;
  try {
    int work_stages=0;
    const std::vector<std::string> options{
        std::string("checkpoint=")+argv[1],std::string("models=")+argv[2],
        "spark=off","reuse=off","audio=generate","quant=dit=int8","quant=text=int8",
        "quant=vae-video-dec=fp16","cfg=1","shift=12/3","sampler=lcm","cuda-graph=off", "lora=none",
        "knots=1,0.9882352948188782,0.9729729890823364,0.9523809552192688,0.9230769276618958,0.8780487775802612,0.800000011920929,0.6315789222717285,0"};
    std::vector<const char*> pointers;
    for (const auto& option:options) pointers.push_back(option.c_str());
    std::unique_ptr<tela_engine,decltype(&tela_close)> engine(tela_open(pointers.data(),int(pointers.size())),tela_close);
    require(bool(engine),tela_error(nullptr));
    tela_set_progress(engine.get(),[](void* context,const tela_progress_event* event) {
      switch (event->stage) {
        case TELA_STAGE_ENCODE_START: case TELA_STAGE_ENCODE_DONE: case TELA_STAGE_SAMPLE_START:
        case TELA_STAGE_BLOCK: case TELA_STAGE_STEP_X0: case TELA_STAGE_DECODE_START:
        case TELA_STAGE_DECODE_DONE: case TELA_STAGE_DONE: ++*static_cast<int*>(context); break;
        default: break;
      }
    },&work_stages);
    empty_audio(engine.get());
    require(tela_get_audio_latent(nullptr,nullptr,nullptr,nullptr,nullptr)!=0,"required null getter pointers");
    const float* data=nullptr;
    require(tela_get_audio_latent(nullptr,&data,nullptr,nullptr,nullptr)!=0 &&
        std::string_view(tela_error(nullptr)).find("tela_get_audio_latent")!=std::string_view::npos,
        "null engine with valid data output");
    require(tela_get_audio_latent(engine.get(),nullptr,nullptr,nullptr,nullptr)!=0,"required data output");
    require(std::string_view(tela_error(nullptr)).find("tela_get_audio_latent")!=std::string_view::npos,
            "getter error identifies the API");
    for (const char* option:{"controlnet=missing.safetensors","control=missing.png"}) {
      require(tela_set(engine.get(),&option,1)!=0,"ControlNet is not supported by SM70");
      require(std::string_view(tela_error(engine.get())).find("does not support --controlnet / --control")!=std::string_view::npos,
              "canonical capability gate refuses ControlNet before loading");
      empty_audio(engine.get());
    }
    for (const char* option:{"latent-upscaler=missing.safetensors","latent-upscaler=missing.safetensors:2+1",
        "latent-upscaler=missing.safetensors:denoise=0.5","stop-after-step=1","resume-step=1","decode=off"}) {
      require(tela_set(engine.get(),&option,1)!=0,"unsupported option must fail");
      require(std::string_view(tela_error(engine.get())).find("not supported")!=std::string_view::npos,"early backend refusal");
      empty_audio(engine.get());
    }
    for (const char* option:{"controlnet=off","control=none","latent-upscaler=off","stop-after-step=off","resume-step=0","decode=on"})
      require(tela_set(engine.get(),&option,1)==0,"default option must remain valid");
    std::ifstream file(argv[3],std::ios::binary);
    require(bool(file),"approved prompt opens");
    const std::string prompt{std::istreambuf_iterator<char>(file),{}};
    tela_inputs input{};
    input.prompt=prompt.c_str();input.width=31;input.height=1152;input.frames=141;input.seed=702026;input.cfg_scale=1;
    tela_outputs out{};
    require(tela_render(engine.get(),&input,&out)!=0 && !out.frames && !out.latent && !work_stages,"invalid geometry before encode");
    for (const int side:{8192,16384}) {
      input.width=side;input.height=side;input.frames=5;
      require(tela_render(engine.get(),&input,&out)!=0 && !out.frames && !out.audio && !out.latent && !work_stages &&
              std::string_view(tela_error(engine.get())).find("bounded indexing")!=std::string_view::npos,
              "bounded decode geometry before encode");
      empty_audio(engine.get());
    }
    tela_cancel(engine.get());
    require(tela_free_vram(engine.get())==0,"free after failed calls/cancel flag");
    empty_audio(engine.get());
    require(work_stages==0,"admission-only diagnostic must not encode, sample or decode");
    std::puts("api_admission PASS; real public API, no model kernel execution");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr,"api_admission FAIL: %s\n",error.what());return 1;
  }
}
