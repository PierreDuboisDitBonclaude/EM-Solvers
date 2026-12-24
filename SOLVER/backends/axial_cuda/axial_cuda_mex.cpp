#define NOMINMAX
#include "mex.h"
#include <windows.h>
#include <cmath>
using Project=int (*)(const double*,int,const double*,int,const double*,int,const double*,int,double*,double*);
using Extended=int (*)(const double*,int,const double*,int,const double*,int,const double*,int,int,double**);
void check(bool ok){
    if(!ok)mexErrMsgIdAndTxt("Axial:CUDAInput","Invalid axial CUDA arguments.");
}
HMODULE library(const mxArray* name){
    check(mxIsChar(name));
    char* path=mxArrayToString(name);check(path!=nullptr);
    HMODULE handle=LoadLibraryExA(path,nullptr,LOAD_WITH_ALTERED_SEARCH_PATH);
    mxFree(path);
    if(!handle)mexErrMsgIdAndTxt("Axial:CUDABuild","Cannot load CUDA library.");
    return handle;
}
int count(double v){
    check(v>=1&&v<=10000000&&v==std::floor(v));return int(v);
}
void expanded(mxArray** out,int n,const mxArray** a){
    for(int i=0;i<n-1;++i)check(mxIsDouble(a[i])&&!mxIsComplex(a[i])&&!mxIsSparse(a[i])&&
        mxGetNumberOfDimensions(a[i])==2&&!mxIsEmpty(a[i]));
#ifdef AXIAL_GREEN
    check(n==6&&mxGetM(a[0])==43&&mxGetNumberOfElements(a[1])==8&&
        mxGetM(a[2])==2&&mxGetM(a[3])==2&&mxGetNumberOfElements(a[4])==1);
    int ns=count(mxGetN(a[0])),nr=count(mxGetN(a[2])),nq=count(mxGetN(a[3]));
    check(nr<=128&&nq<=128);
    int L=count(mxGetScalar(a[4])),np=0,rows=9*ns;
    const double *r=mxGetPr(a[2]),*q=mxGetPr(a[3]);
    const char* symbol="green_project_extended";
#else
    check(n==4&&mxGetNumberOfElements(a[2])==5);
    const double* dims=mxGetPr(a[2]);
    int ns=count(dims[0]),nr=count(dims[1]),np=count(dims[2]),L=count(dims[3]),rows=9*nr;
    check((dims[4]==0||dims[4]==1)&&mxGetM(a[0])==7*ns+3*nr+5&&mxGetN(a[0])==4*L);
    int nq=int(dims[4]);
    check(mxGetNumberOfElements(a[1])==np+1&&np<=ns);
    const double* offsets=mxGetPr(a[1]);
    check(offsets[0]==0&&offsets[np]==ns);
    for(int j=1;j<=np;++j)check(offsets[j]>offsets[j-1]&&offsets[j]==std::floor(offsets[j]));
    const double *r=nullptr,*q=nullptr;
    const char* symbol="bessel_project_extended";
#endif
    check(L==1||L==2||L==4);
    double* dest[4];
    for(int j=0;j<4;++j){out[j]=mxCreateDoubleMatrix(rows,L,mxREAL);dest[j]=mxGetPr(out[j]);}
    HMODULE handle=library(a[n-1]);
    auto fn=reinterpret_cast<Extended>(GetProcAddress(handle,symbol));
    int err=fn?fn(mxGetPr(a[0]),ns,mxGetPr(a[1]),np,r,nr,q,nq,L,dest):-1;
    FreeLibrary(handle);
    if(err)mexErrMsgIdAndTxt("Axial:CUDA","Extended CUDA projection failed (status %d).",err);
}
void mexFunction(int nl,mxArray** out,int n,const mxArray** a){
    if(nl==4){expanded(out,n,a);return;}
#ifdef AXIAL_GREEN
    check(n==5&&nl==2);
    check(mxGetM(a[0])==43&&mxGetNumberOfElements(a[1])==8&&mxGetM(a[2])==2&&mxGetM(a[3])==2);
    check(mxGetN(a[2])<=128&&mxGetN(a[3])<=128);
    int rows=int(mxGetN(a[0])),cols=9;
    const double* q=mxGetPr(a[3]);int nq=int(mxGetN(a[3]));
#else
    check(n==4&&nl==2);
    check(mxGetM(a[0])==15&&mxGetM(a[1])==3&&mxGetNumberOfElements(a[2])==1);
    int rows=3,cols=int(mxGetN(a[1]));
    const double* q=nullptr;int nq=0;
#endif
    for(int i=0;i<n-1;++i)check(mxIsDouble(a[i])&&!mxIsComplex(a[i])&&!mxIsSparse(a[i])&&
        !mxIsEmpty(a[i])&&mxGetN(a[i])<=10000000);
    check(mxIsChar(a[n-1]));
    for(int i=0;i<2;++i)out[i]=mxCreateDoubleMatrix(rows,cols,mxREAL);
    HMODULE handle=library(a[n-1]);
#ifdef AXIAL_GREEN
    auto fn=reinterpret_cast<Project>(GetProcAddress(handle,"green_project_axial"));
#else
    auto fn=reinterpret_cast<Project>(GetProcAddress(handle,"bessel_project_axial"));
#endif
    int err=fn?fn(mxGetPr(a[0]),int(mxGetN(a[0])),mxGetPr(a[1]),int(mxGetN(a[1])),
        mxGetPr(a[2]),int(mxGetN(a[2])),q,nq,mxGetPr(out[0]),mxGetPr(out[1])):-1;
    FreeLibrary(handle);
    if(err)mexErrMsgIdAndTxt("Axial:CUDA","CUDA projection failed (status %d).",err);
}
