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

using prepare_function=int (*)(int,int,
    const double*,const double*,const double*,const double*,
    const double*,const double*,const double*,const double*,
    const double*,const double*,const double*,const double*,
    const double*,const double*,const double*,const double*,double*,char*,int);
using evaluate_function=int (*)(int,int,const double*,const double*,const double*,
    double,int,double*,double*,double*,double*,char*,int);

#ifdef _WIN32
static HMODULE library=nullptr;
#else
static void* library=nullptr;
#endif
static prepare_function prepare_optimized=nullptr;
static evaluate_function evaluate_optimized=nullptr;

static void load_library(const char* path) {
    if (library) return;
#ifdef _WIN32
    library=LoadLibraryA(path);
    if (library) {
        prepare_optimized=reinterpret_cast<prepare_function>(GetProcAddress(
            library,"swe_cuda_horizontal_band_optimized_prepare"));
        evaluate_optimized=reinterpret_cast<evaluate_function>(GetProcAddress(
            library,"swe_cuda_horizontal_band_optimized_evaluate_prepared"));
    }
#else
    library=dlopen(path,RTLD_NOW);
    if (library) {
        prepare_optimized=reinterpret_cast<prepare_function>(dlsym(
            library,"swe_cuda_horizontal_band_optimized_prepare"));
        evaluate_optimized=reinterpret_cast<evaluate_function>(dlsym(
            library,"swe_cuda_horizontal_band_optimized_evaluate_prepared"));
    }
#endif
    if (library) mexLock();
}

static const double* imaginary_or_zero(const mxArray* input,
    std::vector<double>& storage) {
    const double* imaginary=mxGetPi(input);
    if (!imaginary) {
        storage.assign(mxGetNumberOfElements(input),0.0);
        imaginary=storage.data();
    }
    return imaginary;
}

void mexFunction(int nlhs,mxArray* plhs[],int nrhs,const mxArray* prhs[]) {
    if (nrhs!=20 || nlhs!=8)
        mexErrMsgIdAndTxt("swe:horizontalBandOptimizedUsage",
            "Inputs dll,N,maxM,q1p,q2p,q1n,q2n,logdiag,C,D,B,aM,bM,aU,bU,r,theta,phi,k,pointGroup; eight outputs.");
    for (int index=1;index<nrhs;++index)
        if (!mxIsDouble(prhs[index]) || mxIsSparse(prhs[index]))
            mexErrMsgIdAndTxt("swe:horizontalBandOptimizedType",
                "Numeric inputs must be full Double arrays.");

    char* path=mxArrayToString(prhs[0]);
    if (!path) mexErrMsgIdAndTxt("swe:horizontalBandOptimizedPath",
        "Invalid CUDA library path.");
    load_library(path); mxFree(path);
    if (!library || !prepare_optimized || !evaluate_optimized)
        mexErrMsgIdAndTxt("swe:horizontalBandOptimizedLoad",
            "Optimized horizontal-band CUDA API is unavailable.");

    const int N=static_cast<int>(mxGetScalar(prhs[1]));
    const int maximum_m=static_cast<int>(mxGetScalar(prhs[2]));
    const int point_count=static_cast<int>(mxGetNumberOfElements(prhs[15]));
    const int point_group=static_cast<int>(mxGetScalar(prhs[19]));
    const size_t coefficient_count=static_cast<size_t>(N)*(maximum_m+1);
    const size_t diagonal_count=static_cast<size_t>((maximum_m<N) ? maximum_m+2 : N+1);
    const size_t vertical_count=static_cast<size_t>(N)+1;
    if (N<1 || maximum_m<0 || maximum_m>N
            || (point_group!=1 && point_group!=2)
            || mxGetNumberOfElements(prhs[3])!=coefficient_count
            || mxGetNumberOfElements(prhs[4])!=coefficient_count
            || mxGetNumberOfElements(prhs[5])!=coefficient_count
            || mxGetNumberOfElements(prhs[6])!=coefficient_count
            || mxGetNumberOfElements(prhs[7])!=diagonal_count
            || mxGetNumberOfElements(prhs[8])!=coefficient_count
            || mxGetNumberOfElements(prhs[9])!=coefficient_count
            || mxGetNumberOfElements(prhs[10])!=coefficient_count
            || mxGetNumberOfElements(prhs[11])!=vertical_count
            || mxGetNumberOfElements(prhs[12])!=vertical_count
            || mxGetNumberOfElements(prhs[13])!=vertical_count
            || mxGetNumberOfElements(prhs[14])!=vertical_count
            || mxGetNumberOfElements(prhs[16])!=static_cast<mwSize>(point_count)
            || mxGetNumberOfElements(prhs[17])!=static_cast<mwSize>(point_count))
        mexErrMsgIdAndTxt("swe:horizontalBandOptimizedShape",
            "Optimized horizontal-band input shapes are inconsistent.");

    std::vector<double> q1p_zero,q2p_zero,q1n_zero,q2n_zero;
    const double* q1p_imag=imaginary_or_zero(prhs[3],q1p_zero);
    const double* q2p_imag=imaginary_or_zero(prhs[4],q2p_zero);
    const double* q1n_imag=imaginary_or_zero(prhs[5],q1n_zero);
    const double* q2n_imag=imaginary_or_zero(prhs[6],q2n_zero);
    double upload_ms=0.0,kernel_timings[6]={0.0,0.0,0.0,0.0,0.0,0.0};
    char error[1024]={0};
    if (prepare_optimized(N,maximum_m,
            mxGetPr(prhs[3]),q1p_imag,mxGetPr(prhs[4]),q2p_imag,
            mxGetPr(prhs[5]),q1n_imag,mxGetPr(prhs[6]),q2n_imag,
            mxGetPr(prhs[7]),mxGetPr(prhs[8]),mxGetPr(prhs[9]),
            mxGetPr(prhs[10]),mxGetPr(prhs[11]),mxGetPr(prhs[12]),
            mxGetPr(prhs[13]),mxGetPr(prhs[14]),&upload_ms,error,1024)!=0)
        mexErrMsgIdAndTxt("swe:horizontalBandOptimizedPrepare","%s",error);

    const size_t component_count=static_cast<size_t>(point_count);
    std::vector<double> output_real(6*component_count,0.0);
    std::vector<double> output_imag(6*component_count,0.0);
    std::vector<double> status(component_count,0.0);
    if (evaluate_optimized(N,point_count,mxGetPr(prhs[15]),mxGetPr(prhs[16]),
            mxGetPr(prhs[17]),mxGetScalar(prhs[18]),point_group,
            output_real.data(),output_imag.data(),status.data(),kernel_timings,
            error,1024)!=0)
        mexErrMsgIdAndTxt("swe:horizontalBandOptimizedRuntime","%s",error);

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
    plhs[7]=mxCreateDoubleMatrix(1,7,mxREAL);
    double* timings=mxGetPr(plhs[7]);
    timings[0]=upload_ms;
    for (int index=0;index<6;++index) timings[index+1]=kernel_timings[index];
}

