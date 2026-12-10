#include "kernels/attn/compat.h"

#include <cmath>
#include <exception>
#include <memory>
#include <string>

namespace {
namespace dense=h3::attn::compat;
thread_local std::string error;
struct Binding { dense::DensePlan plan; dense::Args args; };
}

extern "C" const char* dense_error() { return error.c_str(); }
extern "C" void* dense_create(int queries,int keys,int heads,int layout) {
  try {
    auto result=std::make_unique<Binding>();
    auto view=[&](int rows) -> dense::View<__half> {
      return {nullptr,layout==2 ? 3*heads*128 : (layout ? heads*128 : 128),
          layout ? 128 : std::int64_t(rows)*128,std::int64_t(rows)*heads*128*(layout==2 ? 3 : 1)};
    };
    result->args={view(queries),view(keys),view(keys),
        {nullptr,heads*128,128,std::int64_t(queries)*heads*128},nullptr,1.f/std::sqrt(128.f)};
    result->plan=dense::plan({queries,keys,heads,1,heads,128,128},result->args,0);
    return result.release();
  } catch(const std::exception& e) { error=e.what();return nullptr; }
}
extern "C" void dense_destroy(void* handle) { delete static_cast<Binding*>(handle); }
extern "C" std::size_t dense_bytes(void* handle) { return static_cast<Binding*>(handle)->plan.scratch_bytes; }
extern "C" int dense_run(void* handle,__half* q,__half* k,__half* v,float* out,float* lse,
                          void* scratch,std::size_t size,cudaStream_t stream) {
  try {
    auto& binding=*static_cast<Binding*>(handle);
    auto args=binding.args;
    args.q.data=q;args.k.data=k;args.v.data=v;args.out.data=out;args.lse=lse;
    dense::attend(binding.plan,args,scratch,size,stream);
    return 0;
  } catch(const std::exception& e) { error=e.what();return 1; }
}
