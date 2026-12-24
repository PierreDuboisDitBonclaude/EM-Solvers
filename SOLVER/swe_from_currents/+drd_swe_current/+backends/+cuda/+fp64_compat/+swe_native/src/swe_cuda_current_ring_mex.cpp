#include "mex.h"
#include <algorithm>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

using project_function=int (*)(int,int,const int*,int,double,double,
    const double*,const double*,const double*,const double*,
    const double*,const double*,const double*,const double*,
    const double*,const double*,double*,double*,double*,double*,
    double*,char*,int);

#ifdef _WIN32
static HMODULE library=nullptr;
#else
static void* library=nullptr;
#endif
static project_function project=nullptr;

static void load_library(const char* path) {
    if (library) return;
#ifdef _WIN32
    library=LoadLibraryA(path);
    if (library) project=reinterpret_cast<project_function>(
        GetProcAddress(library,"swe_cuda_current_ring_project"));
#else
    library=dlopen(path,RTLD_NOW);
    if (library) project=reinterpret_cast<project_function>(
        dlsym(library,"swe_cuda_current_ring_project"));
#endif
    if (library) mexLock();
}
static const double* imaginary_or_zero(const mxArray* input,
    std::vector<double>& storage) {
    const double* value=mxGetPi(input);
    if (!value) {
        storage.assign(mxGetNumberOfElements(input),0.0);
        value=storage.data();
    }
    return value;
}

static void require_shape(const mxArray* input,mwSize rows,mwSize columns,
                          const char* name) {
    if (!mxIsDouble(input) || mxIsSparse(input)
            || mxGetM(input)!=rows || mxGetN(input)!=columns)
        mexErrMsgIdAndTxt("swe:currentCudaShape",
            "%s has an inconsistent shape or type.",name);
}

void mexFunction(int nlhs,mxArray* plhs[],int nrhs,const mxArray* prhs[]) {
    if ((nrhs!=11 && nrhs!=12) || nlhs!=3)
        mexErrMsgIdAndTxt("swe:currentCudaUsage",
            "Inputs dll,N,k,eta,theta,kr,j,j2,Jr,Jtheta,Jphi and optional "
            "active m; three outputs.");
    char* path=mxArrayToString(prhs[0]);
    if (!path) mexErrMsgIdAndTxt("swe:currentCudaPath","Invalid DLL path.");
    load_library(path); mxFree(path);
    if (!library || !project)
        mexErrMsgIdAndTxt("swe:currentCudaLoad",
            "The CUDA current projection API is unavailable.");
    for (int index=1;index<nrhs;++index)
        if (!mxIsDouble(prhs[index]) || mxIsSparse(prhs[index]))
            mexErrMsgIdAndTxt("swe:currentCudaType","Inputs must be full Double arrays.");
    const int N=static_cast<int>(mxGetScalar(prhs[1]));
    const int ring_count=static_cast<int>(mxGetNumberOfElements(prhs[4]));
    const int M=2*N+1;
    std::vector<int> modes;
    if (nrhs==12) {
        if (!mxIsDouble(prhs[11]) || mxIsSparse(prhs[11])
                || mxIsComplex(prhs[11]))
            mexErrMsgIdAndTxt("swe:currentCudaModes","Active m must be real Double values.");
        const mwSize mode_count=mxGetNumberOfElements(prhs[11]);
        const double* requested=mxGetPr(prhs[11]);
        modes.resize(mode_count);
        for (mwIndex index=0;index<mode_count;++index) {
            modes[index]=static_cast<int>(requested[index]);
            if (requested[index]!=modes[index] || modes[index]<-N || modes[index]>N)
                mexErrMsgIdAndTxt("swe:currentCudaModes","Active m must be integers in [-N,N].");
        }
    } else {
        modes.resize(M);
        for (int index=0;index<M;++index) modes[index]=index-N;
    }
    const int mode_count=static_cast<int>(modes.size());
    if (N<1 || ring_count<1 || mxGetNumberOfElements(prhs[5])!=static_cast<mwSize>(ring_count))
        mexErrMsgIdAndTxt("swe:currentCudaInput","Invalid N or ring vectors.");
    require_shape(prhs[6],ring_count,N,"j");
    require_shape(prhs[7],ring_count,N,"j2");
    if (mode_count<1) mexErrMsgIdAndTxt("swe:currentCudaModes","At least one m is required.");
    require_shape(prhs[8],ring_count,mode_count,"Jr");
    require_shape(prhs[9],ring_count,mode_count,"Jtheta");
    require_shape(prhs[10],ring_count,mode_count,"Jphi");
    const mwSize dims[2]={static_cast<mwSize>(mode_count),static_cast<mwSize>(N)};
    plhs[0]=mxCreateNumericArray(2,dims,mxDOUBLE_CLASS,mxCOMPLEX);
    plhs[1]=mxCreateNumericArray(2,dims,mxDOUBLE_CLASS,mxCOMPLEX);
    std::vector<double> jr_zero,jt_zero,jp_zero;
    double timings[3]={0.0,0.0,0.0};
    char error[1024]={0};
    const int status=project(N,ring_count,modes.data(),mode_count,
        mxGetScalar(prhs[2]),mxGetScalar(prhs[3]),
        mxGetPr(prhs[4]),mxGetPr(prhs[5]),mxGetPr(prhs[6]),mxGetPr(prhs[7]),
        mxGetPr(prhs[8]),imaginary_or_zero(prhs[8],jr_zero),
        mxGetPr(prhs[9]),imaginary_or_zero(prhs[9],jt_zero),
        mxGetPr(prhs[10]),imaginary_or_zero(prhs[10],jp_zero),
        mxGetPr(plhs[0]),mxGetPi(plhs[0]),mxGetPr(plhs[1]),mxGetPi(plhs[1]),
        timings,error,1024);
    if (status!=0) mexErrMsgIdAndTxt("swe:currentCudaRuntime","%s",error);
    plhs[2]=mxCreateDoubleMatrix(1,3,mxREAL);
    std::copy(timings,timings+3,mxGetPr(plhs[2]));
}
