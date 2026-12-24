#include <mex.h>
#ifndef STRUT_CPU_ONLY
#include <cuda.h>
#endif
#include <math.h>
#include <limits.h>
#include <stdexcept>
#include <string>
#ifdef STRUT_OCTAVE_MEX_ABI
extern "C" const int __octave_mex_soversion__ = STRUT_OCTAVE_MEX_ABI;
#endif
#define STRUT_FN inline
#include "spectrum_sum.h"
#ifndef STRUT_CPU_ONLY
namespace {
void check(CUresult e) {if(e!=CUDA_SUCCESS){const char* msg=nullptr;cuGetErrorString(e,&msg);throw std::runtime_error(msg?msg:"CUDA driver failure");}}
struct Context {
    CUdevice dev{};CUcontext primary{};bool retained=false,active=false;CUmodule mod{};
    CUdeviceptr ptr[6]={};
    ~Context(){if(active){for(auto p:ptr)if(p)cuMemFree(p);if(mod)cuModuleUnload(mod);CUcontext prev;cuCtxPopCurrent(&prev);}if(retained)cuDevicePrimaryCtxRelease(dev);}
    void begin(const char* path){check(cuInit(0));check(cuDeviceGet(&dev,0));check(cuDevicePrimaryCtxRetain(&primary,dev));retained=true;
        check(cuCtxPushCurrent(primary));active=true;check(cuModuleLoad(&mod,path));}
    void allocate(int j,size_t count,const double* src){check(cuMemAlloc(&ptr[j],count*sizeof(double)));if(src)check(cuMemcpyHtoD(ptr[j],src,count*sizeof(double)));}
};
}
#endif
void mexFunction(int nl,mxArray** out,int nr,const mxArray** a){
    if(nl!=2||nr!=6)mexErrMsgTxt("Expected xyz, directions, real/imag EH, k and PTX path (empty for OpenMP).");
    for(int q=0;q<5;++q)if(!mxIsDouble(a[q])||mxIsComplex(a[q])||mxIsSparse(a[q]))mexErrMsgTxt("Expected full real FP64 buffers.");
    if(mxGetM(a[0])>INT_MAX/6||mxGetM(a[1])>INT_MAX/6||mxGetN(a[0])!=3||mxGetN(a[1])!=3||mxGetN(a[2])!=6||mxGetN(a[3])!=6||
       mxGetM(a[2])!=mxGetM(a[1])||mxGetM(a[3])!=mxGetM(a[1])||mxGetNumberOfElements(a[4])!=1||!mxIsChar(a[5]))mexErrMsgTxt("Inconsistent beam dimensions.");
    int n=(int)mxGetM(a[0]),m=(int)mxGetM(a[1]);double k=mxGetScalar(a[4]);out[0]=mxCreateDoubleMatrix(n,6,mxREAL);out[1]=mxCreateDoubleMatrix(n,6,mxREAL);if(!n||!m)return;
    const double*x=mxGetPr(a[0]),*d=mxGetPr(a[1]),*re=mxGetPr(a[2]),*im=mxGetPr(a[3]);double* u=mxGetPr(out[0]),*v=mxGetPr(out[1]);
    if(mxGetNumberOfElements(a[5])==0){
        #pragma omp parallel for schedule(static) if(1ll*n*m>150000)
        for(int i=0;i<n;++i)spectrum_point(i,n,m,x,d,re,im,k,u,v);
    }else{
#ifdef STRUT_CPU_ONLY
        mexErrMsgTxt("The CPU-only binary does not accept a CUDA kernel.");
#else
        char* path=mxArrayToString(a[5]);if(!path)mexErrMsgTxt("Invalid CUDA kernel path.");
        std::string err;
        try{Context ctx;ctx.begin(path);ctx.allocate(0,3ull*n,x);ctx.allocate(1,3ull*m,d);ctx.allocate(2,6ull*m,re);ctx.allocate(3,6ull*m,im);
            ctx.allocate(4,6ull*n,nullptr);ctx.allocate(5,6ull*n,nullptr);CUfunction fn;check(cuModuleGetFunction(&fn,ctx.mod,"sum_beam"));
            void* args[]={&n,&m,&ctx.ptr[0],&ctx.ptr[1],&ctx.ptr[2],&ctx.ptr[3],&k,&ctx.ptr[4],&ctx.ptr[5]};
            check(cuLaunchKernel(fn,(n+127)/128,1,1,128,1,1,0,nullptr,args,nullptr));
            check(cuMemcpyDtoH(u,ctx.ptr[4],6ull*n*sizeof(double)));check(cuMemcpyDtoH(v,ctx.ptr[5],6ull*n*sizeof(double)));
        }catch(const std::exception& e){err=e.what();}
        mxFree(path);if(!err.empty())mexErrMsgIdAndTxt("struts:SpectrumCUDA","%s",err.c_str());
#endif
    }
}
