#include "check.h"
#include "int8_oracle.h"
#include "models/h3/kernels/video_vae_kernels.h"

using namespace tela;

namespace {
void embedding() {
  using namespace vae;
  constexpr int batch=2, patches=8, sequence=patches+k_dec_suffix_tokens;
  std::vector<float> z(batch*k_latent_channels*patches),post(k_latent_channels*k_latent_channels),bias(k_latent_channels);
  std::vector<float> emb(k_latent_channels*k_dec_dim),eb(k_dec_dim),reg(k_dec_reg_tokens*k_dec_dim);
  for (int i=0;i<int(z.size());++i) z[i]=float(i%41-20)/16.f;
  for (int c=0;c<k_latent_channels;++c) { post[c*k_latent_channels+(c+3)%k_latent_channels]=0.5f; bias[c]=float(c-12)/32; }
  for (int c=0;c<k_dec_dim;++c) { emb[(c%k_latent_channels)*k_dec_dim+c]=float(c%3+1)/4;eb[c]=float(c%11-5)/16; }
  for (int i=0;i<int(reg.size());++i) reg[i]=float(i%97-48)/16;
  oracle::Buffer<float> dz(z),dp(post),db(bias),de(emb),deb(eb),dr(reg);
  oracle::Buffer<__half> out(batch*sequence*k_dec_dim);
  const StaticWeights sw{.post_q_w=dp.pointer,.post_q_b=db.pointer,.x_emb_w=de.pointer,.x_emb_b=deb.pointer,.reg_tokens=dr.pointer};
  launch_embed_fp16(dz.pointer,batch,2,2,2,sw,out.pointer,nullptr);
  const auto actual=out.download();
  for (int b=0;b<batch;++b) for (int row=0;row<sequence;++row) for (int c=0;c<k_dec_dim;++c) {
    double expected=0;
    if (row<patches) {
      const int channel=c%k_latent_channels;
      const double token=__half2float(__float2half_rn(float(double(z[b*k_latent_channels*patches+((channel+3)%k_latent_channels)*patches+row])*0.5+bias[channel])));
      expected=token*double(emb[channel*k_dec_dim+c])+eb[c];
    } else if (row<patches+k_dec_reg_tokens) expected=reg[(row-patches)*k_dec_dim+c];
    check::require(__half2float(actual[(b*sequence+row)*k_dec_dim+c])==__half2float(__float2half_rn(float(expected))),"FP64 embedding postquant/channel axis/batch/register/zero suffix oracle");
  }
  auto alias=sw;alias.post_q_b=reinterpret_cast<float*>(out.pointer);
  check::require(!check::error_of([&]{launch_embed_fp16(dz.pointer,batch,2,2,2,alias,out.pointer,nullptr);}).empty(),"embedding output cannot alias fixed weights");
}
}

int main() {
  return check::run("volta_video_ops",[] {
    embedding();
    constexpr int rows=3,cols=37;
    std::vector<__half> x(rows*cols),dual(rows*2*cols);
    std::vector<float> scale(cols);
    for (int i=0;i<rows*cols;++i) x[i]=__float2half_rn(float(i%17-8)/16.f);
    for (int i=0;i<rows*2*cols;++i) dual[i]=__float2half_rn(float(i%29-14)/8.f);
    for (int i=0;i<cols;++i) scale[i]=float(i%7-3)/8.f;
    oracle::Buffer<__half> dx(x),dd(dual),gated(rows*cols);
    oracle::Buffer<float> ds(scale);
    vae::launch_swiglu_fp16(dd.pointer,gated.pointer,rows,cols,nullptr);
    const auto gate=gated.download();
    for (int r=0;r<rows;++r) for (int c=0;c<cols;++c) {
      const double a=__half2float(dual[r*2*cols+c]),b=__half2float(dual[r*2*cols+cols+c]);
      const auto expected=__float2half_rn(float(a/(1.+std::exp(-a))*b));
      check::require(__half2float(gate[r*cols+c])==__half2float(expected),"SwiGLU halves/tails versus FP64 RNE");
    }
    vae::launch_scaled_add(dx.pointer,gated.pointer,ds.pointer,rows,cols,nullptr);
    const auto added=dx.download();
    for (int r=0;r<rows;++r) for (int c=0;c<cols;++c) {
      const int i=r*cols+c;
      const auto expected=__float2half_rn(float(double(__half2float(x[i]))+double(__half2float(gate[i]))*scale[c]));
      check::require(__half2float(added[i])==__half2float(expected),"scaled residual channel index and RNE");
    }
    oracle::Buffer<unsigned> status(std::vector<unsigned>{0});
    vae::launch_check_fp16(dx.pointer,added.size(),status.pointer,nullptr);
    check::require(status.download()[0]==0,"finite half admitted");
    x[0]=__float2half_rn(NAN);
    oracle::Buffer<__half> bad(x);
    vae::launch_check_fp16(bad.pointer,x.size(),status.pointer,nullptr);
    check::require(status.download()[0]!=0,"nonfinite before clamp is fatal");
    check::require(!check::error_of([&]{vae::launch_swiglu_fp16(dd.pointer,dd.pointer,rows,cols,nullptr);}).empty(),"overlapping SwiGLU refused");
    check::require(!check::error_of([&]{vae::launch_scaled_add(dx.pointer,dx.pointer,ds.pointer,rows,cols,nullptr);}).empty(),"overlapping residual refused");
    const auto half_bad=reinterpret_cast<__half*>(reinterpret_cast<char*>(dx.pointer)+1);
    const auto scale_bad=reinterpret_cast<float*>(reinterpret_cast<char*>(ds.pointer)+1);
    const auto status_bad=reinterpret_cast<unsigned*>(reinterpret_cast<char*>(status.pointer)+1);
    check::require(!check::error_of([&]{vae::launch_swiglu_fp16(half_bad,gated.pointer,rows,cols,nullptr);}).empty(),"misaligned half refused");
    check::require(!check::error_of([&]{vae::launch_scaled_add(dx.pointer,gated.pointer,scale_bad,rows,cols,nullptr);}).empty(),"misaligned scale refused");
    check::require(!check::error_of([&]{vae::launch_check_fp16(dx.pointer,x.size(),status_bad,nullptr);}).empty(),"misaligned status refused");
    for (int n:{0,-1,std::numeric_limits<int>::max()})
      check::require(!check::error_of([&]{vae::launch_swiglu_fp16(dd.pointer,gated.pointer,n,cols,nullptr);}).empty(),"invalid extent refused before launch");
  });
}
