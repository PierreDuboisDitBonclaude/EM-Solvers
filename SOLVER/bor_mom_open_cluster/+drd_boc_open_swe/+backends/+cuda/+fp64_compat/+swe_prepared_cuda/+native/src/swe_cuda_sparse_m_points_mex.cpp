#include "mex.h"
#include <algorithm>
#include <cmath>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

using prepare_function=int (*)(int,int,const int*,const int*,
    const double*,const double*,const double*,const double*,
    const double*,const double*,double*,char*,int);
using evaluate_function=int (*)(int,int,const double*,const double*,const double*,
    double,double*,double*,double*,double*,char*,int);

#ifdef _WIN32
static HMODULE library=nullptr;
#else
static void* library=nullptr;
#endif
static prepare_function prepare_sparse=nullptr;
static evaluate_function evaluate_sparse=nullptr;

static void load_library(const char* path) {
    if (library) return;
#ifdef _WIN32
    library=LoadLibraryA(path);
    if (library) {
        prepare_sparse=reinterpret_cast<prepare_function>(
            GetProcAddress(library,"swe_cuda_sparse_m_prepare"));
        evaluate_sparse=reinterpret_cast<evaluate_function>(
            GetProcAddress(library,"swe_cuda_sparse_m_evaluate_prepared"));
    }
#else
    library=dlopen(path,RTLD_NOW);
    if (library) {
        prepare_sparse=reinterpret_cast<prepare_function>(
            dlsym(library,"swe_cuda_sparse_m_prepare"));
        evaluate_sparse=reinterpret_cast<evaluate_function>(
            dlsym(library,"swe_cuda_sparse_m_evaluate_prepared"));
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
    if (nrhs!=12 || nlhs!=8)
        mexErrMsgIdAndTxt("swe:sparseMUsage",
            "Inputs dll,N,m,offsets,q1,q2,A,B,r,theta,phi,k; eight outputs.");
    for (int index=1;index<nrhs;++index)
        if (!mxIsDouble(prhs[index]) || mxIsSparse(prhs[index]))
            mexErrMsgIdAndTxt("swe:sparseMType","Numeric inputs must be full Double arrays.");

    char* path=mxArrayToString(prhs[0]);
    if (!path) mexErrMsgIdAndTxt("swe:sparseMPath","Invalid CUDA library path.");
    load_library(path); mxFree(path);
    if (!library || !prepare_sparse || !evaluate_sparse)
        mexErrMsgIdAndTxt("swe:sparseMLoad","Sparse-m CUDA API is unavailable.");

    const int N=static_cast<int>(mxGetScalar(prhs[1]));
    const int active_count=static_cast<int>(mxGetNumberOfElements(prhs[2]));
    const int point_count=static_cast<int>(mxGetNumberOfElements(prhs[8]));
    if (N<1 || active_count<1
            || mxGetNumberOfElements(prhs[3])!=static_cast<mwSize>(active_count+1)
            || mxGetNumberOfElements(prhs[9])!=static_cast<mwSize>(point_count)
            || mxGetNumberOfElements(prhs[10])!=static_cast<mwSize>(point_count))
        mexErrMsgIdAndTxt("swe:sparseMShape","Sparse-m input shapes are inconsistent.");

    std::vector<int> m_values(static_cast<size_t>(active_count));
    std::vector<int> offsets(static_cast<size_t>(active_count+1));
    const double* input_m=mxGetPr(prhs[2]);
    const double* input_offsets=mxGetPr(prhs[3]);
    for (int index=0;index<active_count;++index) {
        if (!std::isfinite(input_m[index]) || std::floor(input_m[index])!=input_m[index]
                || input_m[index]<-N || input_m[index]>N)
            mexErrMsgIdAndTxt("swe:sparseMIndex","Active m values are invalid.");
        m_values[index]=static_cast<int>(input_m[index]);
    }
    for (int index=0;index<=active_count;++index) {
        if (!std::isfinite(input_offsets[index])
                || std::floor(input_offsets[index])!=input_offsets[index]
                || input_offsets[index]<0
                || (index>0 && input_offsets[index]<input_offsets[index-1]))
            mexErrMsgIdAndTxt("swe:sparseMOffset","Sparse offsets are invalid.");
        offsets[index]=static_cast<int>(input_offsets[index]);
    }
    if (offsets[0]!=0)
        mexErrMsgIdAndTxt("swe:sparseMOffset","Sparse offsets must begin at zero.");
    const int value_count=offsets[active_count];
    for (int index=4;index<=7;++index)
        if (mxGetNumberOfElements(prhs[index])!=static_cast<mwSize>(value_count))
            mexErrMsgIdAndTxt("swe:sparseMShape","Packed arrays have inconsistent lengths.");

    std::vector<double> zero_q1,zero_q2;
    const double* q1_imag=imaginary_or_zero(prhs[4],zero_q1);
    const double* q2_imag=imaginary_or_zero(prhs[5],zero_q2);
    double upload_ms=0.0,kernel_timings[4]={0.0,0.0,0.0,0.0};
    char error[1024]={0};
    if (prepare_sparse(N,active_count,m_values.data(),offsets.data(),
            mxGetPr(prhs[4]),q1_imag,mxGetPr(prhs[5]),q2_imag,
            mxGetPr(prhs[6]),mxGetPr(prhs[7]),&upload_ms,error,1024)!=0)
        mexErrMsgIdAndTxt("swe:sparseMPrepare","%s",error);

    const size_t component_count=static_cast<size_t>(point_count);
    std::vector<double> output_real(6*component_count,0.0);
    std::vector<double> output_imag(6*component_count,0.0);
    std::vector<double> status(component_count,0.0);
    if (evaluate_sparse(N,point_count,mxGetPr(prhs[8]),mxGetPr(prhs[9]),
            mxGetPr(prhs[10]),mxGetScalar(prhs[11]),output_real.data(),
            output_imag.data(),status.data(),kernel_timings,error,1024)!=0)
        mexErrMsgIdAndTxt("swe:sparseMRuntime","%s",error);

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
    timings[0]=upload_ms;
    timings[1]=kernel_timings[0];
    timings[2]=kernel_timings[1];
    timings[3]=kernel_timings[2];
    timings[4]=kernel_timings[3];
}
