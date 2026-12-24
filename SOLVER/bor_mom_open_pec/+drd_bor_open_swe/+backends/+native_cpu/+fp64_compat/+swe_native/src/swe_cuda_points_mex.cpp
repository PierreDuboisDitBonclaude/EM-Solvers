#include "mex.h"
#include <algorithm>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

using cuda_points_function = int (*)(int,int,const double*,const double*,
    const double*,double,int,const double*,const double*,const double*,
    double*,double*,double*,double*,char*,int);

#ifdef _WIN32
static HMODULE persistent_library=nullptr;
#else
static void* persistent_library=nullptr;
#endif
static cuda_points_function persistent_function=nullptr;

void mexFunction(int nlhs,mxArray* plhs[],int nrhs,const mxArray* prhs[]) {
    if ((nrhs!=7 && nrhs!=8) || nlhs!=8)
        mexErrMsgIdAndTxt("swe:cudaPointUsage",
            "Inputs: dll,Q,r,theta,phi,k,alpha[,farfield]; eight outputs.");
    for (int index=1;index<7;++index) {
        if (!mxIsDouble(prhs[index]) || mxIsSparse(prhs[index]))
            mexErrMsgIdAndTxt("swe:cudaPointType","Numeric inputs must be full Double arrays.");
    }

    char* path=mxArrayToString(prhs[0]);
    if (!path) mexErrMsgIdAndTxt("swe:cudaPath","Invalid CUDA library path.");
    if (!persistent_library) {
#ifdef _WIN32
        persistent_library=LoadLibraryA(path);
        if (persistent_library) persistent_function=reinterpret_cast<cuda_points_function>(
            GetProcAddress(persistent_library,"swe_cuda_evaluate_points"));
#else
        persistent_library=dlopen(path,RTLD_NOW);
        if (persistent_library) persistent_function=reinterpret_cast<cuda_points_function>(
            dlsym(persistent_library,"swe_cuda_evaluate_points"));
#endif
        if (persistent_library) mexLock();
    }
    mxFree(path);
    if (!persistent_library) mexErrMsgIdAndTxt("swe:cudaLoad","Could not load CUDA backend library.");
    if (!persistent_function) mexErrMsgIdAndTxt("swe:cudaSymbol","CUDA point entry point is missing.");

    const mwSize* qdims=mxGetDimensions(prhs[1]);
    if (mxGetNumberOfDimensions(prhs[1])<3 || qdims[0]!=2)
        mexErrMsgIdAndTxt("swe:cudaPointShape","Q must have size 2 x (2N+1) x N.");
    const int M=static_cast<int>(qdims[1]);
    const int N=static_cast<int>(qdims[2]);
    const int point_count=static_cast<int>(mxGetNumberOfElements(prhs[2]));
    if (M!=2*N+1 || mxGetNumberOfElements(prhs[3])!=static_cast<mwSize>(point_count)
        || mxGetNumberOfElements(prhs[4])!=static_cast<mwSize>(point_count)
        || mxGetNumberOfElements(prhs[6])!=static_cast<mwSize>(M*N))
        mexErrMsgIdAndTxt("swe:cudaPointShape","Input shapes are inconsistent.");

    const size_t component_count=static_cast<size_t>(point_count);
    std::vector<double> all_real(6*component_count,0.0);
    std::vector<double> all_imag(6*component_count,0.0);
    std::vector<double> point_status(component_count,0.0);
    std::vector<double> zero_q;
    const double* q_imag=mxGetPi(prhs[1]);
    if (!q_imag) {
        zero_q.assign(mxGetNumberOfElements(prhs[1]),0.0);
        q_imag=zero_q.data();
    }
    double timings[3]={0.0,0.0,0.0};
    char error[1024]={0};
    const int farfield=nrhs==8 && mxGetScalar(prhs[7])!=0.0 ? 1 : 0;
    const int status=persistent_function(N,point_count,
        mxGetPr(prhs[2]),mxGetPr(prhs[3]),mxGetPr(prhs[4]),mxGetScalar(prhs[5]),
        farfield,mxGetPr(prhs[6]),mxGetPr(prhs[1]),q_imag,
        all_real.data(),all_imag.data(),point_status.data(),timings,error,1024);
    if (status!=0) mexErrMsgIdAndTxt("swe:cudaRuntime","%s",error);

    const mwSize dims[2]={static_cast<mwSize>(point_count),1};
    for (int component=0;component<6;++component) {
        plhs[component]=mxCreateNumericArray(2,dims,mxDOUBLE_CLASS,mxCOMPLEX);
        const size_t offset=static_cast<size_t>(component)*component_count;
        std::copy(all_real.begin()+offset,all_real.begin()+offset+component_count,
            mxGetPr(plhs[component]));
        std::copy(all_imag.begin()+offset,all_imag.begin()+offset+component_count,
            mxGetPi(plhs[component]));
    }
    plhs[6]=mxCreateDoubleMatrix(point_count,1,mxREAL);
    std::copy(point_status.begin(),point_status.end(),mxGetPr(plhs[6]));
    plhs[7]=mxCreateDoubleMatrix(1,3,mxREAL);
    std::copy(timings,timings+3,mxGetPr(plhs[7]));
}
