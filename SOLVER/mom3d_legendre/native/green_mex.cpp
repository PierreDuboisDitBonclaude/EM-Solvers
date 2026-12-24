#include "mex.h"
#include "kernel.h"
#include <omp.h>
#include <climits>
#include <cstring>
#ifdef _WIN32
#include <windows.h>
static HMODULE gpu=nullptr;
static void release_gpu(){if(gpu)FreeLibrary(gpu);gpu=nullptr;}
#endif
#include "omp_lifetime.h"
void mexFunction(int nl,mxArray **out,int nr,const mxArray **in){
    mom3d_omp_lifetime();
    if(nl==1&&nr==2&&mxIsChar(in[0])&&mxIsDouble(in[1])&&mxGetNumberOfElements(in[1])==1){
        char word[32]={};mxGetString(in[0],word,sizeof(word));if(std::strcmp(word,"blas_threads"))mexErrMsgTxt("Unknown thread control.");
        int previous=0;
#ifdef _WIN32
        HMODULE lib=GetModuleHandleA("libblas.dll");if(!lib)lib=GetModuleHandleA("libopenblas.dll");
        typedef int(*Get)();typedef void(*Set)(int);Get get=lib?(Get)GetProcAddress(lib,"openblas_get_num_threads"):nullptr;
        Set set=lib?(Set)GetProcAddress(lib,"openblas_set_num_threads"):nullptr;if(get&&set){previous=get();int want=(int)mxGetScalar(in[1]);if(want>0)set(want);}
#endif
        out[0]=mxCreateDoubleScalar(previous);return;
    }
    if(nl!=1||nr!=7)mexErrMsgTxt("Expected two point arrays, k, convention, DLL path, workers, GPU budget.");
    for(int j=0;j<7;j++)if(j!=4&&(!mxIsDouble(in[j])||mxIsSparse(in[j])||mxIsComplex(in[j])||
        (j>=2&&mxGetNumberOfElements(in[j])!=1)))mexErrMsgTxt("Expected real FP64 inputs.");
    if(!mxIsChar(in[4])||mxGetN(in[0])!=3||mxGetN(in[1])!=3)mexErrMsgTxt("Invalid Green kernel shapes.");
    size_t n=mxGetM(in[0]),m=mxGetM(in[1]);if(n==0||m==0||n>INT_MAX/m)mexErrMsgTxt("Invalid tile size.");
    const double *x=mxGetPr(in[0]),*y=mxGetPr(in[1]);double k=mxGetScalar(in[2]),s=mxGetScalar(in[3]);
    out[0]=mxCreateDoubleMatrix(n,m,mxCOMPLEX);double *re=mxGetPr(out[0]),*im=mxGetPi(out[0]);
    if(!mxIsEmpty(in[4])){
#ifdef _WIN32
        typedef int (*Fn)(int,int,const double*,const double*,double,double,double*,double*,double);
        if(!gpu){char* path=mxArrayToString(in[4]);gpu=LoadLibraryA(path);mxFree(path);if(!gpu)mexErrMsgTxt("Cannot load 3D MoM CUDA library.");mexAtExit(release_gpu);}
        Fn f=reinterpret_cast<Fn>(GetProcAddress(gpu,"mom3d_transfer"));int rc=f?f((int)n,(int)m,x,y,k,s,re,im,mxGetScalar(in[6])):-1;
        if(rc)mexErrMsgIdAndTxt("MoM3D:CUDA","Green tile CUDA status %d.",rc);return;
#else
        mexErrMsgTxt("Windows CUDA bridge required.");
#endif
    }
    int workers=(int)mxGetScalar(in[5]);if(workers<=0)workers=omp_get_max_threads();
    #pragma omp parallel for schedule(static) num_threads(workers) if(n*m>=4096)
    for(int a=0;a<(int)(n*m);a++){size_t i=a%n,j=a/n;
        helmholtz(x[i]-y[j],x[i+n]-y[j+m],x[i+2*n]-y[j+2*m],k,s,re[a],im[a]);}
}
