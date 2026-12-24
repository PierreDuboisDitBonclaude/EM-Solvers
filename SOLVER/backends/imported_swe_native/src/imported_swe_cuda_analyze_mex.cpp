#include "mex.h"
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

using analyze_function = int (*)(int,int,const double*,const double*,
    const double*,const double*,const double*,const double*,const double*,
    const double*,const double*,const double*,const double*,const double*,
    const double*,double,double,double,double*,double*,char*,int);
using radial_function = int (*)(int,int,double,double*,double*,double*,
    double*,double*,char*,int);

#ifdef _WIN32
static HMODULE library_handle=nullptr;
#else
static void* library_handle=nullptr;
#endif
static analyze_function analyze=nullptr;
static radial_function radial=nullptr;

static void load_library(const mxArray* path_value) {
    char* path=mxArrayToString(path_value);
    if (!path) mexErrMsgIdAndTxt("imported_swe_cuda:Path","Invalid DLL path.");
    if (!library_handle) {
#ifdef _WIN32
        library_handle=LoadLibraryA(path);
        if (library_handle) {
            analyze=reinterpret_cast<analyze_function>(
                GetProcAddress(library_handle,"imported_swe_cuda_analyze"));
            radial=reinterpret_cast<radial_function>(
                GetProcAddress(library_handle,"imported_swe_cuda_radial"));
        }
#else
        library_handle=dlopen(path,RTLD_NOW);
        if (library_handle) {
            analyze=reinterpret_cast<analyze_function>(
                dlsym(library_handle,"imported_swe_cuda_analyze"));
            radial=reinterpret_cast<radial_function>(
                dlsym(library_handle,"imported_swe_cuda_radial"));
        }
#endif
        if (library_handle) mexLock();
    }
    mxFree(path);
    if (!library_handle)
        mexErrMsgIdAndTxt("imported_swe_cuda:Load",
            "Could not load the CUDA library.");
}

static std::string text(const mxArray* value,const char* name) {
    if (!mxIsChar(value))
        mexErrMsgIdAndTxt("imported_swe_cuda:Text","%s must be text.",name);
    char* source=mxArrayToString(value);
    if (!source) mexErrMsgIdAndTxt("imported_swe_cuda:Text",
        "Could not read %s.",name);
    std::string result(source);
    mxFree(source);
    return result;
}

void mexFunction(int nlhs,mxArray* plhs[],int nrhs,const mxArray* prhs[]) {
    if (nrhs==5 && mxIsChar(prhs[0]) && text(prhs[0],"operation")=="radial") {
        if (nlhs!=3)
            mexErrMsgIdAndTxt("imported_swe_cuda:RadialUsage",
                "Use [z,z2,info]=mex('radial',dll,family,N,x).");
        load_library(prhs[1]);
        if (!radial) mexErrMsgIdAndTxt("imported_swe_cuda:Load",
            "Could not load imported_swe_cuda_radial from the CUDA library.");
        const std::string family=text(prhs[2],"family");
        int family_code=-1;
        if (family=="j") family_code=0;
        else if (family=="y") family_code=1;
        else if (family=="h1") family_code=2;
        else if (family=="h2") family_code=3;
        if (family_code<0)
            mexErrMsgIdAndTxt("imported_swe_cuda:RadialFamily",
                "Radial family must be j, y, h1 or h2.");
        const double n_value=mxGetScalar(prhs[3]);
        const double x=mxGetScalar(prhs[4]);
        if (!mxIsDouble(prhs[3]) || !mxIsDouble(prhs[4]) || n_value<1.0 ||
                n_value!=static_cast<int>(n_value))
            mexErrMsgIdAndTxt("imported_swe_cuda:RadialInput",
                "N and x must be valid double scalars.");
        const int N=static_cast<int>(n_value);
        plhs[0]=mxCreateDoubleMatrix(1,N,mxCOMPLEX);
        plhs[1]=mxCreateDoubleMatrix(1,N,mxCOMPLEX);
        plhs[2]=mxCreateDoubleMatrix(1,7,mxREAL);
        char error[1024]={0};
        const int status=radial(family_code,N,x,mxGetPr(plhs[0]),
            mxGetPi(plhs[0]),mxGetPr(plhs[1]),mxGetPi(plhs[1]),
            mxGetPr(plhs[2]),error,1024);
        if (status!=0)
            mexErrMsgIdAndTxt("imported_swe_cuda:RadialRuntime","%s",error);
        return;
    }
    if (nrhs!=12 || nlhs!=1)
        mexErrMsgIdAndTxt("imported_swe_cuda:Usage",
            "Inputs dll,Cr,Ctheta,Cphi,theta,alpha,r1,r2,beta,k,eta,radius.");
    load_library(prhs[0]);
    if (!analyze)
        mexErrMsgIdAndTxt("imported_swe_cuda:Load",
            "Could not load imported_swe_cuda_analyze from the CUDA library.");
    for (int index=1;index<nrhs;++index)
        if (!mxIsDouble(prhs[index]) || mxIsSparse(prhs[index]))
            mexErrMsgIdAndTxt("imported_swe_cuda:Type",
                "Numeric CUDA inputs must be full double arrays.");
    const mwSize* dims=mxGetDimensions(prhs[1]);
    const int M=static_cast<int>(dims[0]);
    const int T=static_cast<int>(dims[1]);
    const int N=(M-1)/2;
    if (M!=2*N+1 || mxGetNumberOfElements(prhs[2])!=static_cast<mwSize>(M*T)
        || mxGetNumberOfElements(prhs[3])!=static_cast<mwSize>(M*T))
        mexErrMsgIdAndTxt("imported_swe_cuda:Shape","Input shapes are inconsistent.");
    const mwSize qdims[3]={2,static_cast<mwSize>(M),static_cast<mwSize>(N)};
    plhs[0]=mxCreateNumericArray(3,qdims,mxDOUBLE_CLASS,mxCOMPLEX);
    std::vector<double> zeros_c(static_cast<size_t>(M)*T,0.0);
    std::vector<double> zeros_r(N,0.0);
    auto imag_or=[&](const mxArray* value,const std::vector<double>& zeros) {
        const double* data=mxGetPi(value); return data ? data : zeros.data();
    };
    char error[1024]={0};
    const int status=analyze(N,T,
        mxGetPr(prhs[1]),imag_or(prhs[1],zeros_c),
        mxGetPr(prhs[2]),imag_or(prhs[2],zeros_c),
        mxGetPr(prhs[3]),imag_or(prhs[3],zeros_c),mxGetPr(prhs[4]),
        mxGetPr(prhs[5]),mxGetPr(prhs[6]),imag_or(prhs[6],zeros_r),
        mxGetPr(prhs[7]),imag_or(prhs[7],zeros_r),mxGetPr(prhs[8]),
        mxGetScalar(prhs[9]),mxGetScalar(prhs[10]),mxGetScalar(prhs[11]),
        mxGetPr(plhs[0]),mxGetPi(plhs[0]),error,1024);
    if (status!=0) mexErrMsgIdAndTxt("imported_swe_cuda:Runtime","%s",error);
}
