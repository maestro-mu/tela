#include "kernels/linear/compat.h"
#include <exception>
#include <string>
namespace { thread_local std::string error; }
extern "C" {
const char* baseline_error() { return error.c_str(); }
std::size_t baseline_bytes(int m,int n,int k) {
  try { return h3::linear::compat::int8_bytes({m,n,k,2048}); }
  catch (const std::exception& e) { error=e.what(); return 0; }
}
int baseline_run(const void* x,const float* xs,void* w,float* ws,const __nv_bfloat16* bias,
                  __nv_bfloat16* y,int m,int n,int k,void* scratch,std::size_t bytes,cudaStream_t stream) {
  try {
    h3::linear::compat::int8({m,n,k,2048},{.codes=x,.scale=xs,.rows=m,.cols=k},
        {.codes=w,.scale=ws,.bias=bias,.rows=n,.cols=k},y,scratch,bytes,stream);
    return 0;
  } catch (const std::exception& e) { error=e.what(); return 1; }
}
}
