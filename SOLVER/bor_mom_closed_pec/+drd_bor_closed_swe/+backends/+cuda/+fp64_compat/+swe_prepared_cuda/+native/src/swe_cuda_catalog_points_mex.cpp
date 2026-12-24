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

using prepare_function=int (*)(int,const double*,const double*,const double*,
    int,const double*,const double*,const double*,const double*,int,double*,char*,int);
using evaluate_function=int (*)(int,int,const double*,const double*,const double*,
    double,double*,double*,double*,int,double*,char*,int);

#ifdef _WIN32
static HMODULE library=nullptr;
#else
static void* library=nullptr;
#endif
static prepare_function prepare_catalog=nullptr;
static evaluate_function evaluate_catalog=nullptr;

static void load_library(const char* path) {
    if (library) return;
#ifdef _WIN32
    library=LoadLibraryA(path);
    if (library) {
        prepare_catalog=reinterpret_cast<prepare_function>(
            GetProcAddress(library,"swe_cuda_catalog_prepare_points"));
        evaluate_catalog=reinterpret_cast<evaluate_function>(
            GetProcAddress(library,"swe_cuda_catalog_evaluate_points_prepared"));
    }
#else
    library=dlopen(path,RTLD_NOW);
    if (library) {
        prepare_catalog=reinterpret_cast<prepare_function>(
            dlsym(library,"swe_cuda_catalog_prepare_points"));
        evaluate_catalog=reinterpret_cast<evaluate_function>(
            dlsym(library,"swe_cuda_catalog_evaluate_points_prepared"));
    }
#endif
    if (library) mexLock();
}

void mexFunction(int nlhs,mxArray* plhs[],int nrhs,const mxArray* prhs[]) {
    if (nrhs!=13 || nlhs!=8)
        mexErrMsgIdAndTxt("swe:catalogUsage",
            "Inputs dll,Q,r,theta,phi,k,alpha,catalogN,A,B,diagonal,next,variant; eight outputs.");
    for (int index=1;index<nrhs;++index)
        if (!mxIsDouble(prhs[index]) || mxIsSparse(prhs[index]))
            mexErrMsgIdAndTxt("swe:catalogType","Numeric inputs must be full Double arrays.");
    char* path=mxArrayToString(prhs[0]);
    if (!path) mexErrMsgIdAndTxt("swe:catalogPath","Invalid CUDA library path.");
    load_library(path); mxFree(path);
    if (!library || !prepare_catalog || !evaluate_catalog)
        mexErrMsgIdAndTxt("swe:catalogLoad","Catalog CUDA API is unavailable.");

    const mwSize* qdims=mxGetDimensions(prhs[1]);
    if (mxGetNumberOfDimensions(prhs[1])<3 || qdims[0]!=2)
        mexErrMsgIdAndTxt("swe:catalogShape","Q must have size 2 x (2N+1) x N.");
    const int M=static_cast<int>(qdims[1]),N=static_cast<int>(qdims[2]);
    const int point_count=static_cast<int>(mxGetNumberOfElements(prhs[2]));
    const int catalog_N=static_cast<int>(mxGetScalar(prhs[7]));
    const size_t catalog_count=static_cast<size_t>(catalog_N)*(catalog_N+3)/2;
    if (M!=2*N+1 || mxGetNumberOfElements(prhs[3])!=static_cast<mwSize>(point_count)
        || mxGetNumberOfElements(prhs[4])!=static_cast<mwSize>(point_count)
        || mxGetNumberOfElements(prhs[6])!=static_cast<mwSize>(M*N)
        || catalog_N<N || mxGetNumberOfElements(prhs[8])!=catalog_count
        || mxGetNumberOfElements(prhs[9])!=catalog_count
        || mxGetNumberOfElements(prhs[10])!=static_cast<mwSize>(catalog_N+1)
        || mxGetNumberOfElements(prhs[11])!=static_cast<mwSize>(catalog_N+1))
        mexErrMsgIdAndTxt("swe:catalogShape","Input shapes are inconsistent.");

    const size_t q_count=mxGetNumberOfElements(prhs[1]);
    std::vector<double> zero_q;
    const double* q_imag=mxGetPi(prhs[1]);
    if (!q_imag) { zero_q.assign(q_count,0.0); q_imag=zero_q.data(); }
    double prepare_timing[2]={0.0,0.0},kernel_timing[3]={0.0,0.0,0.0};
    char error[1024]={0};
    const int runtime_variant=static_cast<int>(mxGetScalar(prhs[12]));
    if (prepare_catalog(N,mxGetPr(prhs[6]),mxGetPr(prhs[1]),q_imag,
            catalog_N,mxGetPr(prhs[8]),mxGetPr(prhs[9]),mxGetPr(prhs[10]),
            mxGetPr(prhs[11]),runtime_variant,prepare_timing,error,1024)!=0)
        mexErrMsgIdAndTxt("swe:catalogPrepare","%s",error);

    const size_t component_count=static_cast<size_t>(point_count);
    std::vector<double> output_real(6*component_count,0.0);
    std::vector<double> output_imag(6*component_count,0.0);
    std::vector<double> status(component_count,0.0);
    if (evaluate_catalog(N,point_count,mxGetPr(prhs[2]),mxGetPr(prhs[3]),
            mxGetPr(prhs[4]),mxGetScalar(prhs[5]),output_real.data(),
            output_imag.data(),status.data(),runtime_variant,
            kernel_timing,error,1024)!=0)
        mexErrMsgIdAndTxt("swe:catalogRuntime","%s",error);

    const mwSize dims[2]={static_cast<mwSize>(point_count),1};
    for (int component=0;component<6;++component) {
        plhs[component]=mxCreateNumericArray(2,dims,mxDOUBLE_CLASS,mxCOMPLEX);
        const size_t offset=static_cast<size_t>(component)*component_count;
        std::copy(output_real.begin()+offset,output_real.begin()+offset+component_count,
            mxGetPr(plhs[component]));
        std::copy(output_imag.begin()+offset,output_imag.begin()+offset+component_count,
            mxGetPi(plhs[component]));
    }
    plhs[6]=mxCreateDoubleMatrix(point_count,1,mxREAL);
    std::copy(status.begin(),status.end(),mxGetPr(plhs[6]));
    plhs[7]=mxCreateDoubleMatrix(1,5,mxREAL);
    double* timings=mxGetPr(plhs[7]);
    timings[0]=prepare_timing[0]; timings[1]=prepare_timing[1];
    timings[2]=kernel_timing[0]; timings[3]=kernel_timing[1];
    timings[4]=kernel_timing[2];
}
