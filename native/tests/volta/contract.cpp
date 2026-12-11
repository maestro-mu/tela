#include "check.h"
#include "gpu/capability.h"
#include "kernels/norm/f32.h"

#include <limits>
#include <array>

using namespace tela;

int main() {
  return check::run("volta_contract", [] {
    alignas(16) std::array<float, 32> values{};
    alignas(16) unsigned status = 0;
    const norm::f32::Rows map{.mods=1,.stride=4};
    const auto rejects = [](auto call) {
      const auto error = check::error_of(call);
      check::require(error.find("compat:") != std::string::npos || error.find("FP32") != std::string::npos,
                     "malformed FP32 binding rejected before launch");
    };
    rejects([&] { norm::f32::modulate(values.data(),values.data(),values.data()+8,map,0,1,4,&status,nullptr); });
    rejects([&] { norm::f32::gate(values.data(),values.data()+1,values.data()+8,map,0,1,4,&status,nullptr); });
    rejects([&] { norm::f32::modulate(values.data(),values.data()+8,values.data()+16,map,
        std::numeric_limits<int>::max(),2,4,&status,nullptr); });
    rejects([&] { norm::f32::swiglu(values.data(),values.data()+1,1,4,&status,nullptr); });
    rejects([&] { norm::f32::swiglu(nullptr,values.data(),1,4,&status,nullptr); });
    rejects([&] { norm::f32::check_finite(values.data(),std::numeric_limits<std::size_t>::max(),&status,nullptr); });
    rejects([&] { norm::f32::check_finite(values.data(),1,reinterpret_cast<unsigned*>(values.data()),nullptr); });
    rejects([&] { norm::f32::accumulate(nullptr,&status,nullptr); });
    rejects([&] { norm::f32::accumulate(&status,&status,nullptr); });
    rejects([&] { norm::f32::accumulate(reinterpret_cast<unsigned*>(reinterpret_cast<char*>(values.data())+1),&status,nullptr); });
    auto alias_map = map; alias_map.row_mod=reinterpret_cast<const int*>(values.data());
    rejects([&] { norm::f32::modulate(values.data(),values.data()+8,values.data()+16,alias_map,0,1,4,&status,nullptr); });
    rejects([&] { norm::f32::gate(values.data(),values.data()+8,values.data()+16,alias_map,0,1,4,&status,nullptr); });
    alias_map=map; alias_map.ranges=reinterpret_cast<const norm::Range*>(values.data()); alias_map.count=1;
    rejects([&] { norm::f32::modulate(values.data(),values.data()+8,values.data()+16,alias_map,0,1,4,&status,nullptr); });
    rejects([&] { norm::f32::modulate(values.data(),reinterpret_cast<const float*>(&status),values.data()+16,map,0,1,4,&status,nullptr); });
    rejects([&] { norm::f32::gate(values.data(),values.data()+8,reinterpret_cast<const float*>(&status),map,0,1,4,&status,nullptr); });
    rejects([&] { norm::f32::swiglu(values.data(),values.data()+16,1,4,reinterpret_cast<unsigned*>(values.data()),nullptr); });
    const int cubins[] = {80, 86, 89, 120};
    for (int cc : {61, 70, 75, 80, 86, 89, 120}) {
      const gpu::Facts facts{.cc = cc, .has_fp8 = cc >= 89, .has_fp4 = cc == 120};
      for (bool modern : {false, true}) for (bool volta : {false, true}) {
        const gpu::Build build{modern, volta, cubins, 80};
        const auto c = gpu::capability(facts, build);
        check::require(c.bf16_fp32 == (cc == 70 && volta) && c.int8_split == c.bf16_fp32,
                       "foundation requires both hardware and built backend");
        check::require(c.model == (cc >= 80 && modern), "model capability");
        check::require(check::error_of([&] { gpu::require_model(facts, build); }).empty() == c.model,
                       "model load guard agrees with capability");
      }
      if (cc < 80) {
        check::require(check::error_of([&] { gpu::pick(facts, {}); }).empty()==gpu::capability(facts,gpu::compiled_backends()).model,
                       "profile admission follows integrated build capability");
        for (auto format : {linear::Format::int8, linear::Format::bf16, linear::Format::int4, linear::Format::nvfp4})
          check::require(!gpu::supported(format, facts), "storage support does not imply model support");
        for (auto path : {attn::Path::mma_int8_f16, attn::Path::mma_int8, attn::Path::mma_fp8, attn::Path::mma_fp4})
          check::require(!gpu::supported(path, facts), "modern attention is unavailable");
      }
    }
    const int sm86[] = {86};
    for (int cc:{61,70,75,86}) for (bool volta:{false,true}) for (bool dense:{false,true})
      for (bool dit:{false,true}) for (bool pipeline:{false,true}) {
        const gpu::Build build{.volta=volta,.volta_dense=dense,.volta_dit=dit,.volta_pipeline=pipeline};
        check::require(gpu::capability({.cc=cc},build).model==(cc==70 && volta && dense && dit && pipeline),
                       "full native capability requires all built stages and hardware");
      }
    for (int cc : {61, 70, 75, 86, 89, 120}) for (bool integrated : {false, true}) {
      const gpu::Build build{.volta = true, .volta_dense = true, .volta_dit = integrated};
      const gpu::Facts facts{.cc = cc};
      check::require(gpu::capability(facts, build).dit_block == (cc == 70 && integrated), "limited block capability is scoped");
      for (auto format : {linear::Format::bf16, linear::Format::int8, linear::Format::int4, linear::Format::nvfp4}) {
        const bool legal = cc == 70 && integrated && (format == linear::Format::bf16 || format == linear::Format::int8);
        check::require(check::error_of([&] { gpu::pick_block(facts, build, {.storage = format}); }).empty() == legal,
                       "limited storage policy rejects unsupported ISA before load");
      }
    }
    for (gpu::BlockFeatures features : {gpu::BlockFeatures{.cfg = 2}, {.spark = true}, {.dwd = true},
                                        {.reuse = true}, {.window = true}, {.lora = true}})
      check::require(!check::error_of([&] { gpu::pick_block({.cc = 70}, {.volta = true, .volta_dense = true, .volta_dit = true}, features); }).empty(),
                     "unsupported features fail before plan without silent fallback");
    for (int cc : {70, 75, 80}) for (bool dense : {false, true}) for (bool volta : {false, true}) {
      const auto capability = gpu::capability({.cc = cc}, {.volta = volta, .volta_dense = dense});
      check::require(capability.dense_full_fp32 == (cc == 70 && dense && volta) && !capability.model,
                     "optional full D128 leaf does not enable model inference");
    }
    check::require(!gpu::capability({.cc = 80}, {true, false, sm86, 86}).model, "sm86 build cannot run on sm80");
    check::require(gpu::capability({.cc = 89}, {true, false, sm86, 0}).model, "native minor compatibility");
    check::require(!gpu::capability({.cc = 120}, {true, false, sm86, 0}).model, "real-only build cannot cross major CC");
    check::require(gpu::capability({.cc = 120}, {true, false, sm86, 86}).model, "PTX forward compatibility");
    const int sm120[] = {120};
    check::require(gpu::capability({.cc = 120}, {.modern = true, .exact = sm120}).model &&
                   !gpu::capability({.cc = 121}, {.modern = true, .exact = sm120}).model, "a target requires exact CC");
    check::require(gpu::capability({.cc = 121}, {.modern = true, .family = sm120}).model &&
                   !gpu::capability({.cc = 130}, {.modern = true, .family = sm120}).model, "f target stays within family");
    {
      for (int cc : {86, 89, 120}) {
        const gpu::Facts f{.cc = cc, .has_fp8 = cc >= 89, .has_fp4 = cc == 120};
        const auto profile = gpu::pick(f, {}, {true, false, cubins, 80});
        check::require(profile.precision.weights == linear::Format::int8 && profile.precision.linear == linear::Path::base,
                       "modern linear defaults unchanged");
        check::require(profile.precision.dense == (cc >= 89 ? attn::Path::mma_fp8 : attn::Path::mma_int8),
                       "modern dense defaults unchanged");
        const bool executable = gpu::capability(f, gpu::compiled_backends()).model;
        check::require(check::error_of([&] { gpu::pick(f, {}); }).empty() == executable, "actual build gate");
      }
    }
  });
}
