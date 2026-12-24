#include "green_modal_cuda_api.hpp"
#include "../+native_cpu/green_transport_mex.hpp"
#include <algorithm>
#include <limits>
#include <string>
#include <stdexcept>
#include <vector>
#include <windows.h>
#ifdef max
#undef max
#endif
#ifdef min
#undef min
#endif

namespace {
std::string text(const mxArray *v) {
  char *p=mxArrayToString(v);
  std::string s=p?p:"";
  mxFree(p); return s;
}
struct Library {
  HMODULE handle;
  explicit Library(const std::string &path) : handle(LoadLibraryA(path.c_str())) {
    if(!handle) throw std::runtime_error("Could not load modal CUDA library.");
  }
  ~Library() { FreeLibrary(handle); }
};
HMODULE memory_library=nullptr;
std::string memory_library_path;
void release_memory_library() {
  if(memory_library) FreeLibrary(memory_library);
  memory_library=nullptr;memory_library_path.clear();
}
HMODULE memory_probe_library(const std::string& path) {
  if(memory_library && memory_library_path==path) return memory_library;
  release_memory_library();
  memory_library=LoadLibraryA(path.c_str());
  if(!memory_library) throw std::runtime_error("Could not load CUDA memory probe.");
  memory_library_path=path;
  static bool registered=false;
  if(!registered) {mexAtExit(release_memory_library);registered=true;}
  return memory_library;
}
void require_matrix(const mxArray *v,int n,int columns) {
  if(!mxIsDouble(v)||mxGetM(v)!=static_cast<mwSize>(n)||mxGetN(v)!=static_cast<mwSize>(columns))
    throw std::runtime_error("Invalid modal CUDA input matrix.");
}
std::vector<int> rings(const mxArray *v,int n,int &count) {
  if(!mxIsDouble(v)||mxGetNumberOfElements(v)!=static_cast<mwSize>(n))
    throw std::runtime_error("Invalid ring vector.");
  std::vector<int> result(n);
  count=0;
  for(int p=0;p<n;++p) {
    double r=mxGetPr(v)[p];
    if(!std::isfinite(r)||r<1||r>n||r!=std::floor(r))
      throw std::runtime_error("Invalid ring identifier.");
    result[p]=static_cast<int>(r)-1;
    count=std::max(count,result[p]+1);
  }
  std::vector<int> sizes(count,0);
  for(int r:result) ++sizes[r];
  if(std::find(sizes.begin(),sizes.end(),0)!=sizes.end())
    throw std::runtime_error("Ring identifiers must be contiguous.");
  return result;
}
}

void mexFunction(int nl,mxArray **out,int nr,const mxArray **in) {
  if(nr==2 && nl==1 && mxIsChar(in[0]) && text(in[0])=="memory") {
    try {
      HMODULE library=memory_probe_library(text(in[1]));
      using Probe=int (*)(double*);
      auto probe=reinterpret_cast<Probe>(GetProcAddress(library,"green_cuda_available_memory_v1"));
      if(!probe) throw std::runtime_error("CUDA memory probe missing; rebuild the backend.");
      out[0]=mxCreateDoubleMatrix(1,2,mxREAL);
      if(probe(mxGetPr(out[0]))) throw std::runtime_error("CUDA memory query failed.");
      return;
    } catch(const std::exception& e) {mexErrMsgIdAndTxt("green:MemoryProbe","%s",e.what());}
  }
  if((nr!=23 && nr!=25 && nr!=26)||nl!=7)
    mexErrMsgIdAndTxt("green_surface_transfer:ModalCUDA","Invalid modal CUDA call.");
  try {
    GreenModalCudaArgs a{};
    const bool spectrum=nr==26 && mxGetScalar(in[25])!=0;
    const std::string precision=text(in[20]);
    if(precision!="double_double"&&precision!="quad_double"&&precision!="fp64_scaled"&&precision!="fp64_compat")
      throw std::runtime_error("Unsupported compiled CUDA precision.");
    a.limbs=precision=="fp64_compat"?0:(precision=="fp64_scaled"?1:(precision=="double_double"?2:4));
    a.direct=nr>24 && mxGetScalar(in[24])!=0;
    a.ns=static_cast<int>(mxGetM(in[0])); a.nt=static_cast<int>(mxGetM(in[4]));
    if(a.ns<1||a.nt<1) throw std::runtime_error("Empty modal surface.");
    require_matrix(in[0],a.ns,3); require_matrix(in[1],a.ns,3);
    require_matrix(in[4],a.nt,3); require_matrix(in[5],a.nt,3);
    require_matrix(in[8],1,3); require_matrix(in[9],3,3);
    a.sx=mxGetPr(in[0]); a.jr=mxGetPr(in[1]); a.ji=mxGetPi(in[1]);
    std::vector<double> zero(3*a.ns,0);
    if(!a.ji) a.ji=zero.data();
    a.weight=mxGetPr(in[2]); a.tx=mxGetPr(in[4]); a.normal=mxGetPr(in[5]);
    a.origin=mxGetPr(in[8]); a.rotation=mxGetPr(in[9]);
    auto sr=rings(in[3],a.ns,a.source_rings),tr=rings(in[7],a.nt,a.target_rings);
    if(a.direct) {
      a.source_rings=1; std::fill(sr.begin(),sr.end(),0);
      a.target_rings=a.nt; for(int i=0;i<a.nt;++i) tr[i]=i;
    }
    a.source_ring=sr.data(); a.target_ring=tr.data();
    std::vector<int> sizes(a.source_rings,0);
    for(int r:sr) ++sizes[r];
    const int minimum=*std::min_element(sizes.begin(),sizes.end());
    const int first=-minimum/2,last=(minimum-1)/2;
    std::vector<int> modes;
    a.automatic_modes=mxIsEmpty(in[10]);
    if(a.direct) { modes.push_back(0); a.automatic_modes=0; }
    else if(a.automatic_modes) {
      for(int m=first;m<=last;++m) modes.push_back(m);
    } else for(mwSize i=0;i<mxGetNumberOfElements(in[10]);++i) {
      const double m=mxGetPr(in[10])[i];
      if(m<first||m>last||m!=std::floor(m)) throw std::runtime_error("Mode exceeds Nyquist range.");
      if(std::find(modes.begin(),modes.end(),static_cast<int>(m))==modes.end())
        modes.push_back(static_cast<int>(m));
    }
    a.mode_count=static_cast<int>(modes.size()); a.modes=modes.data();
    a.mode_tolerance=mxGetScalar(in[11]);
    a.geometry_tolerance=mxGetScalar(in[13]);
    a.target_weight=mxGetPr(in[6]);
    a.resample=!a.direct && !mxIsEmpty(in[12]);
    std::vector<int> kr,ka,ks=sizes;
    if(spectrum) { a.resample=0; }
    else if(a.resample) {
      const mwSize n=mxGetNumberOfElements(in[12]);
      if(n!=1&&n!=sizes.size()) throw std::runtime_error("Invalid kernel_phi_count size.");
      for(int r=0;r<a.source_rings;++r) {
        const double count=mxGetPr(in[12])[n==1?0:r];
        if(!std::isfinite(count)||count<3||count>10000000||count!=std::floor(count))
          throw std::runtime_error("Invalid kernel_phi_count.");
        ks[r]=static_cast<int>(count);
        for(int p=0;p<ks[r];++p) { kr.push_back(r); ka.push_back(p); }
      }
    } else { kr=sr; ka.assign(a.ns,0); }
    a.kernel_count=static_cast<int>(kr.size());
    a.kernel_ring=kr.data(); a.kernel_azimuth=ka.data(); a.kernel_sizes=ks.data();
    if(static_cast<double>(a.kernel_count)*a.mode_count*3*a.limbs>2147483000.0)
      throw std::runtime_error("Modal CUDA workspace exceeds supported indexing range.");
    a.frequency=mxGetScalar(in[14]); a.wave_number=mxGetScalar(in[15]); a.permeability=mxGetScalar(in[16]);
    a.calculate_e=mxGetScalar(in[17])!=0; a.calculate_h=mxGetScalar(in[18])!=0; a.calculate_j=mxGetScalar(in[19])!=0;
    auto payload=drd_green_mex::input(in[22],a.ns);
    a.current=payload;
    a.parameters=drd_green_mex::parameters(nr>23?in[23]:nullptr,a.ns,a.nt);
    a.jrc=payload.real; a.jic=payload.imag; a.jre=payload.real_exponent; a.jie=payload.imag_exponent;
    a.input_limbs=payload.limbs;
    const int output_count=spectrum?a.mode_count:a.nt;
    for(int f=0;f<3;++f) {
      out[f]=mxCreateDoubleMatrix(output_count,3,mxCOMPLEX);
      a.visible[2*f]=mxGetPr(out[f]); a.visible[2*f+1]=mxGetPi(out[f]);
      auto p=drd_green_mex::output(out[4+f],output_count,a.limbs==0?1:a.limbs);
      a.parts[2*f]=p.real; a.parts[2*f+1]=p.imag;
      a.exponents[2*f]=p.real_exponent; a.exponents[2*f+1]=p.imag_exponent;
    }
    std::vector<int> selected(a.mode_count);
    a.selected=selected.data();
    double timing=0; a.timing=&timing;
    Library library(text(in[21]));
    auto run=reinterpret_cast<GreenModalCudaRun>(GetProcAddress(library.handle,
        spectrum?green_modal_cuda_spectrum_entry:green_modal_cuda_entry));
    if(!run) throw std::runtime_error("Modal CUDA entry point missing; rebuild the backend.");
    char error[1024]={0};
    if(run(&a,error,sizeof(error))) throw std::runtime_error(error);
    std::vector<double> kept;
    for(int m=0;m<a.mode_count;++m) if(selected[m]) kept.push_back(modes[m]);
    out[3]=mxCreateDoubleMatrix(1,kept.size(),mxREAL);
    std::copy(kept.begin(),kept.end(),mxGetPr(out[3]));
  } catch(const std::exception &e) {
    mexErrMsgIdAndTxt("green_surface_transfer:ModalCUDA","%s",e.what());
  }
}
