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
using farfield_function=int (*)(int,int,const double*,const double*,
    double*,double*,double*,char*,int);

#ifdef _WIN32
static HMODULE library=nullptr;
#else
static void* library=nullptr;
#endif
static prepare_function prepare_sparse=nullptr;
static farfield_function evaluate_farfield=nullptr;

static void load_library(const char* path) {
    if (library) return;
#ifdef _WIN32
    library=LoadLibraryA(path);
    if (library) {
        prepare_sparse=reinterpret_cast<prepare_function>(
            GetProcAddress(library,"swe_cuda_sparse_m_prepare"));
        evaluate_farfield=reinterpret_cast<farfield_function>(
            GetProcAddress(library,"swe_cuda_sparse_m_farfield_prepared"));
    }
#else
    library=dlopen(path,RTLD_NOW);
    if (library) {
        prepare_sparse=reinterpret_cast<prepare_function>(
            dlsym(library,"swe_cuda_sparse_m_prepare"));
        evaluate_farfield=reinterpret_cast<farfield_function>(
            dlsym(library,"swe_cuda_sparse_m_farfield_prepared"));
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
    if (nrhs!=10 || nlhs!=3)
        mexErrMsgIdAndTxt("swe:sparseMFarfieldUsage",
            "Inputs dll,N,m,offsets,q1,q2,A,B,theta,phi; three outputs.");
    for (int index=1;index<nrhs;++index)
        if (!mxIsDouble(prhs[index]) || mxIsSparse(prhs[index]))
            mexErrMsgIdAndTxt("swe:sparseMFarfieldType",
                "Numeric inputs must be full Double arrays.");

    char* path=mxArrayToString(prhs[0]);
    if (!path) mexErrMsgIdAndTxt("swe:sparseMFarfieldPath","Invalid CUDA library path.");
    load_library(path); mxFree(path);
    if (!library || !prepare_sparse || !evaluate_farfield)
        mexErrMsgIdAndTxt("swe:sparseMFarfieldLoad","Sparse-m far-field CUDA API is unavailable.");

    const int N=static_cast<int>(mxGetScalar(prhs[1]));
    const int active_count=static_cast<int>(mxGetNumberOfElements(prhs[2]));
    const int point_count=static_cast<int>(mxGetNumberOfElements(prhs[8]));
    if (N<1 || active_count<1 || point_count<1
            || mxGetNumberOfElements(prhs[3])!=static_cast<mwSize>(active_count+1)
            || mxGetNumberOfElements(prhs[9])!=static_cast<mwSize>(point_count))
        mexErrMsgIdAndTxt("swe:sparseMFarfieldShape","Input shapes are inconsistent.");

    std::vector<int> m_values(static_cast<size_t>(active_count));
    std::vector<int> offsets(static_cast<size_t>(active_count+1));
    const double* input_m=mxGetPr(prhs[2]);
    const double* input_offsets=mxGetPr(prhs[3]);
    for (int index=0;index<active_count;++index) {
        if (!std::isfinite(input_m[index]) || std::floor(input_m[index])!=input_m[index]
                || input_m[index]<-N || input_m[index]>N)
            mexErrMsgIdAndTxt("swe:sparseMFarfieldIndex","Active m values are invalid.");
        m_values[index]=static_cast<int>(input_m[index]);
    }
    for (int index=0;index<=active_count;++index) {
        if (!std::isfinite(input_offsets[index])
                || std::floor(input_offsets[index])!=input_offsets[index]
                || input_offsets[index]<0
                || (index>0 && input_offsets[index]<input_offsets[index-1]))
            mexErrMsgIdAndTxt("swe:sparseMFarfieldOffset","Sparse offsets are invalid.");
        offsets[index]=static_cast<int>(input_offsets[index]);
    }
    const int value_count=offsets[active_count];
    for (int index=4;index<=7;++index)
        if (mxGetNumberOfElements(prhs[index])!=static_cast<mwSize>(value_count))
            mexErrMsgIdAndTxt("swe:sparseMFarfieldShape","Packed arrays have inconsistent lengths.");

    std::vector<double> zero_q1,zero_q2;
    const double* q1_imag=imaginary_or_zero(prhs[4],zero_q1);
    const double* q2_imag=imaginary_or_zero(prhs[5],zero_q2);
    double upload_ms=0.0,timings[4]={0.0,0.0,0.0,0.0};
    char error[1024]={0};
    if (prepare_sparse(N,active_count,m_values.data(),offsets.data(),
            mxGetPr(prhs[4]),q1_imag,mxGetPr(prhs[5]),q2_imag,
            mxGetPr(prhs[6]),mxGetPr(prhs[7]),&upload_ms,error,1024)!=0)
        mexErrMsgIdAndTxt("swe:sparseMFarfieldPrepare","%s",error);

    const size_t count=static_cast<size_t>(point_count);
    std::vector<double> output_real(2*count,0.0),output_imag(2*count,0.0);
    if (evaluate_farfield(N,point_count,mxGetPr(prhs[8]),mxGetPr(prhs[9]),
            output_real.data(),output_imag.data(),timings,error,1024)!=0)
        mexErrMsgIdAndTxt("swe:sparseMFarfieldRuntime","%s",error);

    const mwSize dims[2]={static_cast<mwSize>(point_count),1};
    for (int component=0;component<2;++component) {
        plhs[component]=mxCreateNumericArray(2,dims,mxDOUBLE_CLASS,mxCOMPLEX);
        const size_t offset=static_cast<size_t>(component)*count;
        std::copy(output_real.begin()+offset,output_real.begin()+offset+count,mxGetPr(plhs[component]));
        std::copy(output_imag.begin()+offset,output_imag.begin()+offset+count,mxGetPi(plhs[component]));
    }
    plhs[2]=mxCreateDoubleMatrix(1,5,mxREAL);
    double* output_timing=mxGetPr(plhs[2]);
    output_timing[0]=upload_ms;
    output_timing[1]=timings[0];
    output_timing[2]=timings[1];
    output_timing[3]=timings[2];
    output_timing[4]=timings[3];
}
