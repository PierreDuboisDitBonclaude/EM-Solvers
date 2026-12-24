#include "mex.h"
#include "swe_field_sparse_precision_wire.hpp"
#include <cmath>
#include <set>
#include <stdexcept>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace {
SweSparsePrecisionFunction backend=nullptr;
void require(bool ok,const char* text) { if(!ok) throw std::runtime_error(text); }
double scalar(const mxArray* p) {
  require(mxIsDouble(p)&&!mxIsComplex(p)&&mxGetNumberOfElements(p)==1&&std::isfinite(mxGetScalar(p)),"Expected finite scalar.");
  return mxGetScalar(p);
}
void real_array(const mxArray* p,std::size_t n) {
  require(mxIsDouble(p)&&!mxIsComplex(p)&&!mxIsSparse(p)&&mxGetNumberOfElements(p)==n,"Invalid real array shape/type.");
}
void load(const mxArray* arg) {
  if(backend) return;
  char* path=mxArrayToString(arg); require(path!=nullptr,"Missing sparse CUDA library path.");
#ifdef _WIN32
  HMODULE library=LoadLibraryA(path);
  if(library) backend=reinterpret_cast<SweSparsePrecisionFunction>(GetProcAddress(library,"swe_field_sparse_precision_v1"));
#else
  void* library=dlopen(path,RTLD_NOW);
  if(library) backend=reinterpret_cast<SweSparsePrecisionFunction>(dlsym(library,"swe_field_sparse_precision_v1"));
#endif
  mxFree(path);require(backend!=nullptr,"Build/load the solver-local sparse precision CUDA backend first.");mexLock();
}
}

void mexFunction(int nlhs,mxArray* plhs[],int nrhs,const mxArray* prhs[]) {
  try {
    require(nrhs==13&&nlhs==11,"Expected 13 sparse precision inputs and 11 outputs.");
    SweSparsePrecisionJob job{};
    const double N=scalar(prhs[1]),L=scalar(prhs[2]),batch=scalar(prhs[12]);
    require(N>=1&&N<=10000000&&N==std::floor(N),"Invalid expansion order.");
    require(L==1||L==2||L==4,"Precision must have one, two or four limbs.");
    require(batch>=1&&batch<=2147483647&&batch==std::floor(batch),"Invalid target batch limit.");
    job.N=int(N);job.limbs=int(L);job.batch_points=static_cast<long long>(batch);
    require(mxIsInt32(prhs[3])&&!mxIsComplex(prhs[3]),"m must be int32.");
    const std::size_t modes=mxGetNumberOfElements(prhs[3]);
    require(modes>=1&&modes<=2*N+1,"Invalid selected mode count.");job.modes=int(modes);
    job.m=static_cast<const int*>(mxGetData(prhs[3]));
    std::set<int> selected;
    for(int i=0;i<job.modes;++i) require(job.m[i]>=-N&&job.m[i]<=N&&selected.insert(job.m[i]).second,"Invalid/duplicate m.");
    const std::size_t qcount=std::size_t(2)*job.N*job.modes*job.limbs;
    real_array(prhs[4],qcount);real_array(prhs[6],qcount);
    require(mxIsInt64(prhs[5])&&mxGetNumberOfElements(prhs[5])==qcount&&
        mxIsInt64(prhs[7])&&mxGetNumberOfElements(prhs[7])==qcount,"Invalid coefficient exponents.");
    job.qr=mxGetPr(prhs[4]);job.qi=mxGetPr(prhs[6]);
    job.qre=static_cast<const long long*>(mxGetData(prhs[5]));job.qie=static_cast<const long long*>(mxGetData(prhs[7]));
    job.points=mxGetM(prhs[8]);require(job.points>0,"No target points.");
    real_array(prhs[8],std::size_t(job.points)*40*(1+2*job.limbs));
    real_array(prhs[9],job.points);real_array(prhs[10],job.points);
    job.geometry=mxGetPr(prhs[8]);job.theta=mxGetPr(prhs[9]);job.phi=mxGetPr(prhs[10]);
    require(mxIsLogicalScalar(prhs[11]),"farfield must be logical scalar.");job.farfield=mxIsLogicalScalarTrue(prhs[11]);
    load(prhs[0]);
    for(int i=0;i<2;++i) plhs[i]=mxCreateDoubleMatrix(job.points,3,mxCOMPLEX);
    for(int i=2;i<6;++i) plhs[i]=mxCreateDoubleMatrix(job.points,3*job.limbs,mxREAL);
    for(int i=6;i<10;++i) plhs[i]=mxCreateNumericMatrix(job.points,3,mxINT64_CLASS,mxREAL);
    plhs[10]=mxCreateDoubleMatrix(1,3,mxREAL);
    job.er=mxGetPr(plhs[0]);job.ei=mxGetPi(plhs[0]);job.hr=mxGetPr(plhs[1]);job.hi=mxGetPi(plhs[1]);
    job.erc=mxGetPr(plhs[2]);job.eic=mxGetPr(plhs[3]);job.hrc=mxGetPr(plhs[4]);job.hic=mxGetPr(plhs[5]);
    job.ere=static_cast<long long*>(mxGetData(plhs[6]));job.eie=static_cast<long long*>(mxGetData(plhs[7]));
    job.hre=static_cast<long long*>(mxGetData(plhs[8]));job.hie=static_cast<long long*>(mxGetData(plhs[9]));
    char message[1024]={0};const int status=backend(&job,message,sizeof(message));
    if(status) throw std::runtime_error(message[0]?message:"Sparse CUDA transport failed.");
    double* timing=mxGetPr(plhs[10]);timing[0]=job.seconds;timing[1]=double(job.batch_points);timing[2]=double(job.points);
  } catch(const std::exception& e) { mexErrMsgIdAndTxt("swe_field:PreparedPrecisionCUDA","%s",e.what()); }
}
