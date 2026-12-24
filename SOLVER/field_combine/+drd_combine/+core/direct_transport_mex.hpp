#pragma once
#include "mex.h"
#include <cmath>
#include <string>
#include <vector>
#include <stdexcept>
#include "direct_transport_arithmetic.hpp"
#ifdef DPT_CUDA_BRIDGE
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#else
#include "direct_transport_mpfr.hpp"
#include "direct_transport_core.hpp"
#ifdef _OPENMP
#include <omp.h>
#ifdef _WIN32
// Import the DLL address even when omp.h would otherwise use a local thunk.
extern "C" __declspec(dllimport) decltype(omp_get_max_threads) omp_get_max_threads;
#endif
#endif
#endif

namespace {
std::string dpt_text(const mxArray* a) {
    char* p=mxArrayToString(a);if(!p)throw std::runtime_error("Expected text.");
    std::string s(p);mxFree(p);return s;
}
void dpt_numeric(const mxArray* a) {
    if(!mxIsDouble(a)||mxIsComplex(a)||mxIsSparse(a))throw std::runtime_error("Expected full real double array.");
}
#ifndef DPT_CUDA_BRIDGE
void dpt_keep_openmp_runtime() {
#if defined(_WIN32) && defined(_OPENMP)
    // Pool threads can outlive this MEX. Keep their actual runtime mapped.
    static const bool retained=[]() {
        HMODULE runtime=nullptr;
        if(!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS|GET_MODULE_HANDLE_EX_FLAG_PIN,
                reinterpret_cast<LPCSTR>(&omp_get_max_threads),&runtime))
            throw std::runtime_error("Cannot retain the OpenMP runtime.");
        return true;
    }();
    (void)retained;
#endif
}
template<class R>void dpt_thread_cleanup() {}
template<>void dpt_thread_cleanup<direct_transport::MpReal>() {
    // Clear on each participating thread, after its last MpReal is destroyed.
    direct_transport::mp_api->free_cache(MPFR_FREE_LOCAL_CACHE);
}
template<class R>void dpt_run(const direct_transport::Input* p,direct_transport::Output* o,const double* size,int threads) {
    dpt_keep_openmp_runtime();
#ifdef _OPENMP
    if(threads>0)omp_set_num_threads(threads);
#endif
#ifdef DPT_FARFIELD
    const long long ns=static_cast<long long>(size[0]),nt=static_cast<long long>(size[1]);
#pragma omp parallel if(nt>32)
    {
#pragma omp for schedule(static)
        for(long long t=0;t<nt;++t)direct_transport::farfield_row<R>(p,o,t,ns,nt,size[2]!=0);
        dpt_thread_cleanup<R>();
    }
#else
    const long long rows=static_cast<long long>(size[0]),count=static_cast<long long>(size[1]);
#pragma omp parallel if(rows>128)
    {
#pragma omp for schedule(static)
        for(long long row=0;row<rows;++row)direct_transport::combine_row<R>(p,o,row,rows,count);
        dpt_thread_cleanup<R>();
    }
#endif
}
#endif
}

void mexFunction(int nlhs,mxArray* plhs[],int nrhs,const mxArray* prhs[]) {
    try {
        if(nrhs!=8||nlhs!=4)throw std::runtime_error("Invalid precision transport call.");
        for(int j=0;j<5;++j)dpt_numeric(prhs[j]);
        const int code=static_cast<int>(mxGetScalar(prhs[3]));
        const double bits_value=mxGetScalar(prhs[4]);
        if(!std::isfinite(bits_value)||bits_value<53||bits_value!=std::floor(bits_value)||bits_value>2147480000.0)
            throw std::runtime_error("Invalid precision_bits.");
        const int bits=static_cast<int>(bits_value);
        const int limbs=code==0?(bits+52)/53:code;
        if(code!=0&&code!=1&&code!=2&&code!=4)throw std::runtime_error("Invalid precision mode.");
#ifdef DPT_FARFIELD
        const int np=9,nout=3,nsizes=3;
#else
        const int np=2,nout=1,nsizes=2;
#endif
        if(mxGetM(prhs[1])!=3||mxGetN(prhs[1])!=np||mxGetNumberOfElements(prhs[2])!=nsizes)
            throw std::runtime_error("Invalid metadata shape.");
        const double* meta=mxGetPr(prhs[1]),*size=mxGetPr(prhs[2]),*data=mxGetPr(prhs[0]);
        for(int j=0;j<2;++j)
            if(!std::isfinite(size[j])||size[j]<1||size[j]!=std::floor(size[j]))throw std::runtime_error("Invalid problem size.");
        direct_transport::Input input[np];
        for(int j=0;j<np;++j){
            double n=meta[3*j],c=meta[3*j+1],offset=meta[3*j+2];
            if(!std::isfinite(n+c+offset)||n<1||c<1||offset<0||n!=std::floor(n)||c!=std::floor(c)||offset!=std::floor(offset)||
                offset+4*n*c>double(mxGetNumberOfElements(prhs[0])))throw std::runtime_error("Invalid payload metadata.");
            long long count=static_cast<long long>(n*c);
            const double* p=data+static_cast<long long>(offset);
            input[j]={p,p+count,p+2*count,p+3*count,static_cast<long long>(n),static_cast<int>(c)};
        }
#ifdef DPT_FARFIELD
        long long ns=static_cast<long long>(size[0]),nt=static_cast<long long>(size[1]),rows=3*nt;
        if(input[0].n!=3*ns||input[1].n!=3*ns||input[2].n!=ns||input[3].n!=3*nt)
            throw std::runtime_error("Inconsistent farfield payload sizes.");
        for(int j=4;j<np;++j)if(input[j].n!=1)throw std::runtime_error("Expected physical scalar.");
#else
        long long rows=static_cast<long long>(size[0]);
        if(input[0].n!=rows*static_cast<long long>(size[1])||input[1].n!=static_cast<long long>(size[1]))
            throw std::runtime_error("Inconsistent field stack sizes.");
#endif
        mwSize dims[3]={static_cast<mwSize>(rows),static_cast<mwSize>(limbs),static_cast<mwSize>(nout)};
        for(int j=0;j<4;++j)plhs[j]=mxCreateNumericArray(3,dims,mxDOUBLE_CLASS,mxREAL);
        direct_transport::Output output[nout];
        for(int j=0;j<nout;++j){
            long long offset=j*rows*limbs;
            output[j]={mxGetPr(plhs[0])+offset,mxGetPr(plhs[1])+offset,mxGetPr(plhs[2])+offset,mxGetPr(plhs[3])+offset,rows,limbs};
        }
#ifdef DPT_CUDA_BRIDGE
        if(code==0)throw std::runtime_error("MPFR is CPU-only.");
        std::string library=dpt_text(prhs[7]);
        using Run=int(*)(int,const double*,long long,const double*,const double*,double*,double*,double*,double*,char*,int);
#ifdef _WIN32
        HMODULE lib=LoadLibraryExA(library.c_str(),nullptr,LOAD_WITH_ALTERED_SEARCH_PATH);
        if(!lib)throw std::runtime_error("Cannot load solver-local CUDA library.");
        Run run=reinterpret_cast<Run>(GetProcAddress(lib,"direct_transport_cuda_run"));
#else
        void* lib=dlopen(library.c_str(),RTLD_NOW|RTLD_LOCAL);
        if(!lib)throw std::runtime_error("Cannot load solver-local CUDA library.");
        Run run=reinterpret_cast<Run>(dlsym(lib,"direct_transport_cuda_run"));
#endif
        char message[1024]={0};
        int status=run?run(code,data,static_cast<long long>(mxGetNumberOfElements(prhs[0])),meta,size,
            mxGetPr(plhs[0]),mxGetPr(plhs[1]),mxGetPr(plhs[2]),mxGetPr(plhs[3]),message,1024):-1;
#ifdef _WIN32
        FreeLibrary(lib);
#else
        dlclose(lib);
#endif
        if(status)throw std::runtime_error(std::string("CUDA transport failed: ")+message);
#else
        int threads=static_cast<int>(mxGetScalar(prhs[6]));
        if(code==1)dpt_run<double>(input,output,size,threads);
        else if(code==2)dpt_run<dd_real>(input,output,size,threads);
        else if(code==4)dpt_run<qd_real>(input,output,size,threads);
        else {
            direct_transport::MpfrApi api(dpt_text(prhs[5]));
            direct_transport::mp_api=&api;direct_transport::mp_bits=bits;
            dpt_run<direct_transport::MpReal>(input,output,size,threads);
            direct_transport::mp_api=nullptr;
        }
#endif
    }catch(const std::exception& e){
        mexErrMsgIdAndTxt("direct_precision:Native", "%s", e.what());
    }
}
