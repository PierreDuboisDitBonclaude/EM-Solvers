#include "gaussian_precise_cuda_api.hpp"
#include "../+native_cpu/gaussian_transport_mex.hpp"
#include <windows.h>
#include <string>
#include <stdexcept>
namespace {
std::string text(const mxArray* a) {
  char* p=mxArrayToString(a); std::string s(p?p:""); mxFree(p); return s;
}
struct Library {
  HMODULE handle;
  explicit Library(const std::string& path):handle(LoadLibraryA(path.c_str())) {
    if(!handle) throw std::runtime_error("Could not load the solver-local Gaussian CUDA library.");
  }
  ~Library(){FreeLibrary(handle);}
};
}
void mexFunction(int nl,mxArray* out[],int nr,const mxArray* in[]) {
  if(nr!=9||(nl!=8&&nl!=10)) mexErrMsgIdAndTxt("gaussian_source:CUDAInput","Invalid precise Gaussian CUDA call.");
  try {
    GaussianPreciseCudaArgs a{};
    const std::string precision=text(in[1]);
    if(precision=="fp64_scaled") a.limbs=1;
    else if(precision=="double_double") a.limbs=2;
    else if(precision=="quad_double") a.limbs=4;
    else throw std::runtime_error("MPFR is not a CUDA backend.");
    a.count=static_cast<int>(mxGetScalar(in[8]));
    a.polarization=static_cast<int>(mxGetScalar(in[4]));
    a.far_field=mxGetScalar(in[5])!=0; a.current=mxGetScalar(in[6])!=0; a.default_power=mxGetScalar(in[7])!=0;
    const char* names[9]={"xyz","position","rotation","normal","taper","angle","k","eta","power"};
    const int counts[9]={a.count*3,3,9,a.count*3,1,1,1,1,1};
    for(int p=0;p<9;++p) {
      a.parameter[p]=drd_gaussian_mex::input(drd_gaussian_mex::field(in[0],names[p]),counts[p],1);
      const auto& v=a.parameter[p];
      if(!v.real) throw std::runtime_error("Missing precise Gaussian parameter.");
      for(int i=0;i<counts[p]*v.limbs;++i)
        if(v.imag[i]!=0) throw std::runtime_error("Physical parameters must be real.");
    }
    for(int f=0;f<3;++f) {
      out[f]=mxCreateDoubleMatrix(a.count,3,mxCOMPLEX);
      a.visible[2*f]=mxGetPr(out[f]); a.visible[2*f+1]=mxGetPi(out[f]);
      auto p=drd_gaussian_mex::output(out[5+f],a.count,a.limbs);
      a.parts[2*f]=p.real; a.parts[2*f+1]=p.imag;
      a.exponents[2*f]=p.real_exponent; a.exponents[2*f+1]=p.imag_exponent;
    }
    out[3]=mxCreateDoubleScalar(0); out[4]=mxCreateDoubleScalar(0);
    a.normalization=mxGetPr(out[3]); a.power=mxGetPr(out[4]);
    if(nl==10) for(int s=0;s<2;++s) {
      auto p=drd_gaussian_mex::output(out[8+s],1,a.limbs,1);
      a.scalar_parts[s]=p.real; a.scalar_exponents[s]=p.real_exponent;
    }
    Library library(text(in[3]));
    auto run=reinterpret_cast<GaussianPreciseCudaRun>(GetProcAddress(library.handle,gaussian_precise_cuda_entry));
    if(!run) throw std::runtime_error("Precise Gaussian CUDA entry point missing.");
    char error[1024]={0};
    if(run(&a,error,sizeof(error))) throw std::runtime_error(error);
  } catch(const std::exception& e) {
    mexErrMsgIdAndTxt("gaussian_source:CUDARuntime","%s",e.what());
  }
}
