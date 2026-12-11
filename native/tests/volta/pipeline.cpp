#include "check.h"
#include "core/check.h"
#include "engine/media.h"
#include "h3/engine.h"
#include "models/h3/request.h"
#include "models/h3/prompt_format.h"
#include "models/h3/stages.h"
#include "models/h3/options.h"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <memory>
#include <sstream>

namespace {
struct Progress {
  h3_engine* engine=nullptr;
  bool cancel=false, valid=true;
  int blocks=0, done=0, previews=0;
  std::vector<h3_stage> stages;
};
void progress(void* ctx,const h3_progress_event* event) {
  auto& p=*static_cast<Progress*>(ctx);
  p.valid &= event->cuda_stream && event->gpu_name && event->quant && std::string_view(event->quant)=="W8A16" &&
      event->frames==141 && event->width==640 && event->height==1152 && event->video_t==42 &&
      event->video_h==72 && event->video_w==40 && event->is_spark==0;
  if (event->stage==H3_STAGE_BLOCK) {
    p.valid &= event->block==(p.blocks%50)+1 && event->step==p.blocks/50;
    ++p.blocks;
    if (p.cancel && event->step==0 && event->block==3) h3_cancel(p.engine);
  } else if (event->stage==H3_STAGE_STEP_X0) {
    p.valid &= event->denoised && event->is_device==1 && event->stage_ms>0;
    ++p.previews;
  } else {
    p.stages.push_back(event->stage);
    if (event->stage==H3_STAGE_DONE) ++p.done;
  }
}
struct RequestProgress {
  h3_engine* engine;
  bool cancel=false, valid=true;
  int previews=0,done=0,blocks=0,codec_stages=0;
};
void request_progress(void* ctx,const h3_progress_event* event) {
  auto& p=*static_cast<RequestProgress*>(ctx);
  p.valid &= event->steps==2 && event->video_t==1 && event->video_h==2 && event->video_w==2 && event->cuda_stream;
  if (event->stage==H3_STAGE_STEP_X0) {
    p.valid &= event->stage_ms>0;
    ++p.previews;
    if (p.cancel && event->step==1) h3_cancel(p.engine);
  }
  if (event->stage==H3_STAGE_BLOCK) ++p.blocks;
  if (event->stage==H3_STAGE_DONE) ++p.done;
  if (event->stage==H3_STAGE_ENCODE_START || event->stage==H3_STAGE_ENCODE_DONE ||
      event->stage==H3_STAGE_DECODE_START || event->stage==H3_STAGE_DECODE_DONE) ++p.codec_stages;
}
void no_audio_latent(h3_engine* engine) {
  float sentinel=0;
  const float* data=&sentinel;
  std::size_t count=1;
  int shape[4]={1,1,1,1},ndim=1;
  check::require(h3_get_audio_latent(engine,&data,&count,shape,&ndim)==0 && !data && !count && !ndim &&
      std::all_of(std::begin(shape),std::end(shape),[](int n) { return n==0; }),
      "SM70 does not publish an unsupported audio latent");
  check::require(h3_get_audio_latent(engine,&data,nullptr,nullptr,nullptr)==0 && !data,
      "audio latent optional output pointers may be null");
}
// Derived small safety fixture from the approved tensors; no rendered-quality/timing claim.
void diagnostic(h3_engine* engine,const h3::Safetensors& source,const std::filesystem::path& directory) {
  using namespace h3;
  model::Request r;
  r.video_t=1;r.video_h=2;r.video_w=2;r.audio_t=5;
  const auto crop_video=[&](const std::vector<float>& values) {
    const auto& shape=source.at("initial_video").shape;
    std::vector<float> out;
    for (int c=0;c<24;++c) for (int y=0;y<2;++y) for (int x=0;x<2;++x)
      out.push_back(values[std::size_t(c)*shape[2]*shape[3]*shape[4]+y*shape[4]+x]);
    return out;
  };
  const int old_audio=int(source.at("initial_audio").shape[3]);
  const auto crop_audio=[&](const std::vector<float>& values) {
    std::vector<float> out;
    for (int c=0;c<64;++c) for (int t=0;t<5;++t) out.push_back(values[c*old_audio+t]);
    return out;
  };
  r.video=crop_video(read_as<float>(source,"initial_video"));
  r.audio=crop_audio(read_as<float>(source,"initial_audio"));
  r.noise_video=r.video;r.noise_audio=r.audio;
  r.clean_video.assign(r.video.size(),0);r.clean_audio.assign(r.audio.size(),0);
  r.text=read_as<__nv_bfloat16>(source,"text_states");
  const int text=int(r.text.size()/model::text_dim);
  const auto positions=check::read<double>(source,"positions");
  std::vector<double> selected;
  for (int row=0;row<text+11;++row) {
    const int original=row<text+5 ? row : row<text+10 ? row+old_audio-5 : text+2*old_audio;
    selected.insert(selected.end(),positions.begin()+original*3,positions.begin()+(original+1)*3);
  }
  const std::array<layout::Segment,3> segments{{{0,text,layout::Kind::text},{text,text+10,layout::Kind::audio},
      {text+10,text+11,layout::Kind::video,1,1,1}}};
  r.layout=layout::regroup(segments,selected,std::vector<std::uint8_t>(text,1));
  const auto sigmas=read_as<float>(source,"sigmas");
  r.sigmas={sigmas[0],sigmas[1],0};r.shift_video=12;r.shift_audio=3;r.audio_scale=4;r.cfg_scale=1;
  const auto noise=read_as<float>(source,"step_noise");
  const auto& vs=source.at("initial_video").shape;
  const auto nv=std::size_t(24)*vs[2]*vs[3]*vs[4];
  r.step_noise_video.push_back(crop_video(noise));
  r.step_noise_audio.push_back(crop_audio(std::vector<float>(noise.begin()+nv,noise.begin()+nv+64*old_audio)));
  std::filesystem::create_directories(directory);
  const auto path=directory/"diagnostic-request.safetensors";
  h3::engine::request::write(r,path);
  const auto name=path.string();
  h3_inputs input{};input.request=name.c_str();input.frames=141;input.cfg_scale=1;
  RequestProgress monitor{engine,true};h3_set_progress(engine,request_progress,&monitor);
  h3_outputs out{};
  check::require(h3_render(engine,&input,&out)!=0 && !out.latent && !out.frames && monitor.previews==2 && monitor.done==0,
                 "final diagnostic X0 cancellation prevents latent publication");
  no_audio_latent(engine);
  monitor=RequestProgress{engine};
  check::require(h3_render(engine,&input,&out)==0 && monitor.valid && monitor.previews==2 && monitor.blocks==100 &&
      monitor.done==1 && monitor.codec_stages==0 && !out.frames && !out.audio && out.latent_floats==96,
      "captured request retry is latent-only with actual steps/geometry and no codec events");
}
std::string prompt_file(const std::filesystem::path& path) {
  std::ifstream file(path,std::ios::binary);
  check::require(bool(file),"prompt file opens");
  return {std::istreambuf_iterator<char>(file),{}};
}
}

int main(int argc,char** argv) {
  using namespace h3;
  if (argc!=6 && !(argc==7 && std::string_view(argv[6])=="--request-only")) return 2;
  return check::run("volta_pipeline",[&] {
    const Safetensors fixture(argv[5]);
    const auto sigmas=read_as<float>(fixture,"sigmas");
    std::ostringstream knots;
    knots<<std::setprecision(9);
    for (std::size_t i=0;i<sigmas.size();++i) knots<<(i ? "," : "")<<sigmas[i];
    const std::vector<std::string> options{
        std::string("checkpoint=")+argv[1],std::string("models=")+argv[2],
        "spark=off","reuse=off","audio=generate","quant=dit=int8","quant=text=int8",
        "quant=vae-video-dec=fp16","cfg=1","shift=12/3","knots="+knots.str(),"cuda-graph=off"};
    std::vector<const char*> pointers;
    for (const auto& option:options) pointers.push_back(option.c_str());
    const auto start=std::chrono::steady_clock::now();
    std::unique_ptr<h3_engine,decltype(&h3_close)> engine(h3_open(pointers.data(),int(pointers.size())),h3_close);
    check::require(bool(engine),std::string("open: ")+h3_error(nullptr));
    check::require(h3_abi_version()==5 && h3_inputs_bytes()==sizeof(h3_inputs),"ABI v5 layout preserved");
    Progress monitor{engine.get()};
    no_audio_latent(engine.get());
    check::require(h3_get_audio_latent(nullptr,nullptr,nullptr,nullptr,nullptr)!=0 &&
        std::string_view(h3_error(nullptr)).find("must not be NULL")!=std::string_view::npos &&
        h3_get_audio_latent(engine.get(),nullptr,nullptr,nullptr,nullptr)!=0,
        "audio latent getter rejects invalid required pointers");
    h3_set_progress(engine.get(),progress,&monitor);
    const auto prompt=prompt_file(argv[3]);
    h3_inputs input{};
    input.prompt=prompt.c_str(); input.width=640; input.height=1152; input.frames=141; input.seed=702026; input.cfg_scale=1;
    h3_outputs out{};
    auto bad=input;
    bad.width=31;
    check::require(h3_render(engine.get(),&bad,&out)!=0 && !out.frames && monitor.stages.empty(),
                   "bad geometry fails before encode or partial publication");
    for (const int side : {8192,16384}) {
      bad=input; bad.frames=5; bad.width=side; bad.height=side;
      check::require(h3_render(engine.get(),&bad,&out)!=0 && !out.frames && monitor.stages.empty() &&
          std::string_view(h3_error(engine.get())).find("bounded indexing")!=std::string_view::npos,
          "decoder indexing bounds fail before text encoding and DiT allocation");
    }
    for (const char* option:{"latent-upscaler=missing.safetensors","latent-upscaler=missing.safetensors:2+1",
                            "latent-upscaler=missing.safetensors:denoise=0.5","stop-after-step=1","resume-step=1","decode=off",
                            "qkv-chunk=64","swiglu-quant=off","spark=on","quant=dit=bf16","quant=text=bf16","quant=vae-video-dec=int4",
                            "quant=vae-video-dec=int8:bf16","window-frames=22","sampler=euler","cfg=2","preload-codecs=on","residency=park"})
      check::require(h3_set(engine.get(),&option,1)!=0,std::string("unsupported setting refused: ")+option);
    for (const char* option:{"latent-upscaler=off","stop-after-step=off","resume-step=0","decode=on"})
      check::require(h3_set(engine.get(),&option,1)==0,std::string("supported default retained: ")+option);
    for (const char* cap:{"vram-budget=1gb","vram-budget=24gb"}) {
      check::require(h3_set(engine.get(),&cap,1)==0,"bounded cap configuration");
      check::require(h3_render(engine.get(),&input,&out)!=0 && !out.frames &&
          std::string_view(h3_error(engine.get())).find("full resident TE exceeds VRAM plan")!=std::string_view::npos,
          "TE cap refused before large allocation");
    }
    const char* automatic="vram-budget=auto";
    check::require(h3_set(engine.get(),&automatic,1)==0,"failed cap can return to automatic plan");
    for (const char* part:{"video-vae","audio-vae"}) {
      const auto value=std::string(part)+"="+argv[1];const char* option=value.c_str();
      check::require(h3_set(engine.get(),&option,1)!=0,"wrong codec schema refused at configure before TE/DiT");
    }
    if (argc==7) {
      const auto tokenizer=engine::find_tokenizer({.models=argv[2],.has_explicit_models=true});
      const auto alternate=std::filesystem::absolute(std::filesystem::path(argv[4])/"tokenizer-root");
      const auto destination=alternate/"text_encoders/local-tokenizer";
      std::filesystem::create_directories(destination);
      std::filesystem::copy(tokenizer,destination,std::filesystem::copy_options::recursive|std::filesystem::copy_options::overwrite_existing);
      const auto models=std::filesystem::path(argv[2]);
      const std::array<std::string,5> changed{{"models="+alternate.string(),
          "text-encoder="+(models/"text_encoders"/model::k_text_int8_file).string(),
          "video-vae="+(models/"vae"/model::k_vae_fp16_file).string(),
          "audio-vae="+(models/"vae"/model::Options{}.audio_vae).string(),"tokenizer=local-tokenizer"}};
      std::array<const char*,5> data;
      for (int i=0;i<5;++i) data[i]=changed[i].c_str();
      check::require(h3_set(engine.get(),data.data(),int(data.size()))==0,"bare tokenizer name resolves under explicit model root");
      diagnostic(engine.get(),fixture,argv[4]);
      no_audio_latent(engine.get());
      check::require(h3_free_vram(engine.get())==0,"request result can release VRAM");
      no_audio_latent(engine.get());return;
    }
    std::vector<std::uint8_t> expected_frames;
    std::vector<float> expected_audio,expected_latent;
    std::size_t warm_free=0,total=0;
    for (int repeat=0;repeat<2;++repeat) {
      monitor=Progress{engine.get()};
      const auto render_start=std::chrono::steady_clock::now();
      check::require(h3_render(engine.get(),&input,&out)==0,std::string("render: ")+h3_error(engine.get()));
      no_audio_latent(engine.get());
      const auto render_end=std::chrono::steady_clock::now();
      check::require(monitor.valid && monitor.blocks==400 && monitor.previews==8 && monitor.done==1,
                     "full block/preview/metadata progress contract");
      check::require(monitor.stages==std::vector<h3_stage>{H3_STAGE_ENCODE_START,H3_STAGE_ENCODE_DONE,
          H3_STAGE_SAMPLE_START,H3_STAGE_DECODE_START,H3_STAGE_DECODE_DONE,H3_STAGE_DONE},"stage order");
      check::require(out.frame_count==141 && out.width==640 && out.height==1152 && out.audio_rate==32000 &&
          out.audio_samples==188000 && out.steps==8 && out.frames && out.audio && out.latent && out.latent_floats==std::size_t(24)*42*72*40,"C output layout");
      check::require(out.is_cache_hit==repeat,"same-engine warm conditioning cache");
      const std::size_t pixels=std::size_t(out.frame_count)*out.width*out.height*3;
      double pcm_square=0,pcm_peak=0;
      for (int i=0;i<out.audio_samples*2;++i) { check::require(std::isfinite(out.audio[i]),"finite PCM"); pcm_square+=double(out.audio[i])*out.audio[i];pcm_peak=std::max(pcm_peak,double(std::abs(out.audio[i]))); }
      check::require(pcm_square>0 && pcm_peak<1,"nonzero unclipped PCM");
      const auto frame_size=pixels/141;
      bool moving=false;
      for (int i=0;i<141;++i) {
        const auto begin=out.frames+i*frame_size;
        const auto [low,high]=std::minmax_element(begin,begin+frame_size);
        check::require(*high>*low,"each frame nonblank");
        if (i) moving |= !std::equal(begin,begin+frame_size,begin-frame_size);
      }
      check::require(moving,"video not frozen");
      for (std::size_t i=0;i<out.latent_floats;++i) check::require(std::isfinite(out.latent[i]),"finite latent");
      for (int i=0;i<out.steps;++i) check::require(std::isfinite(out.step_ms[i]) && out.step_ms[i]>0,"actual step time");
      h3_output_spec spec{};
      check::require(h3_get_output_spec(engine.get(),&spec)==0 && spec.fps==24.f && spec.latent_c==24 &&
          spec.latent_t==42 && spec.latent_h==72 && spec.latent_w==40 && std::string_view(spec.family)=="h3","output spec");
      std::filesystem::create_directories(argv[4]);
      const auto mux_start=std::chrono::steady_clock::now();
      h3::engine::write_clip(out,std::filesystem::path(argv[4])/("native-c-api-"+std::to_string(repeat)+".mp4"));
      std::cout<<"repeat="<<repeat<<" wall_ms="<<std::chrono::duration<double,std::milli>(render_end-render_start).count()
               <<" mux_ms="<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-mux_start).count()<<" encode_ms="<<out.encode_ms<<" pack_ms="<<out.pack_ms<<" sample_ms="<<out.sample_ms
               <<" decode_ms="<<out.decode_ms<<" peak_bytes="<<out.peak_bytes<<std::endl;
      if (!repeat) {
        expected_frames.assign(out.frames,out.frames+pixels);
        expected_audio.assign(out.audio,out.audio+std::size_t(out.audio_samples)*2);
        expected_latent.assign(out.latent,out.latent+out.latent_floats);
        const auto missing="tokenizer="+(std::filesystem::path(argv[4])/"missing-tokenizer").string();
        const char* bad_set=missing.c_str();
        check::require(h3_set(engine.get(),&bad_set,1)!=0,"failed staged configure");
        check::require(std::equal(expected_frames.begin(),expected_frames.end(),out.frames),"failed set preserves prior output ownership");
        monitor=Progress{engine.get(),true};
        check::require(h3_render(engine.get(),&input,&out)!=0 && !out.frames && !out.audio && monitor.done==0,
                       "queued-work cancellation has no published result");
        no_audio_latent(engine.get());
      } else {
        check::require(std::equal(expected_frames.begin(),expected_frames.end(),out.frames) &&
            std::equal(expected_audio.begin(),expected_audio.end(),out.audio) &&
            std::equal(expected_latent.begin(),expected_latent.end(),out.latent),"same-engine warm retry bit exact");
      }
      check::require(h3_free_vram(engine.get())==0,"free_vram succeeds after render/cancel");
      no_audio_latent(engine.get());
      std::size_t free=0;
      CUDA_CHECK(cudaMemGetInfo(&free,&total));
      if (!repeat) warm_free=free;
      else check::require(free==warm_free,"warm full pipeline has zero VRAM leak");
    }
    std::cout<<"total_wall_ms="<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()<<std::endl;
  });
}
