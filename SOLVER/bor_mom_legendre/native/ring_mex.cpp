#include "mex.h"
#include "ring.h"
#include <climits>
#include <omp.h>
#ifdef _WIN32
#include <windows.h>
#endif
void mexFunction(int nl,mxArray** out,int nr,const mxArray** in){
    if(nl!=1||nr!=6)mexErrMsgTxt("Expected d, radial mean, parameters, angular table, Gauss rule, DLL path.");
    for(int j=0;j<5;++j)if(!mxIsDouble(in[j])||mxIsComplex(in[j])||mxIsSparse(in[j]))mexErrMsgTxt("Expected real full doubles.");
    size_t count=mxGetNumberOfElements(in[0]),nodes=mxGetM(in[3]);
    if(count==0||count>INT_MAX/6||nodes>INT_MAX/4||nodes<8||mxGetNumberOfElements(in[1])!=count||
       mxGetNumberOfElements(in[2])!=4||mxGetN(in[3])!=4||mxGetM(in[4])!=8||mxGetN(in[4])!=2||!mxIsChar(in[5]))mexErrMsgTxt("Invalid ring-kernel arguments.");
    int N=(int)count,n=(int)nodes;const double *d=mxGetPr(in[0]),*r=mxGetPr(in[1]),*p=mxGetPr(in[2]),*t=mxGetPr(in[3]),*v=mxGetPr(in[4]);
    out[0]=mxCreateDoubleMatrix(N,6,mxREAL);double* y=mxGetPr(out[0]);
    if(!mxIsEmpty(in[5])){
#ifdef _WIN32
        typedef int (*Fn)(int,const double*,const double*,const double*,int,const double*,const double*,double*);
        char* path=mxArrayToString(in[5]);HMODULE dll=LoadLibraryA(path);mxFree(path);
        if(!dll)mexErrMsgTxt("Cannot load Legendre CUDA library.");
        Fn f=reinterpret_cast<Fn>(GetProcAddress(dll,"legendre_ring_cuda"));
        int rc=f?f(N,d,r,p,n,t,v,y):-1;FreeLibrary(dll);
        if(rc)mexErrMsgIdAndTxt("LegendreBOR:CUDA","Ring kernel failed, CUDA status %d.",rc);
        return;
#else
        mexErrMsgTxt("This CUDA bridge requires Windows.");
#endif
    }
    int workers=p[3]>0?(int)p[3]:omp_get_max_threads();
    #pragma omp parallel for schedule(static) num_threads(workers) if(N>128)
    for(int i=0;i<N;++i)ring_pair(d[i],r[i],(int)p[0],p[1],p[2],t,n,v,y+i,N);
}
