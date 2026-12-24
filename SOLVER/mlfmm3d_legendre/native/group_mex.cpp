#include "mex.h"
#include <omp.h>
#include <vector>
#include <climits>
#include "interactions.h"
#ifdef _WIN32
#include <windows.h>
static HMODULE module=nullptr;
static void release(){if(module)FreeLibrary(module);module=nullptr;}
#endif
#include "../../mom3d_legendre/native/omp_lifetime.h"
void mexFunction(int nl,mxArray**out,int nr,const mxArray**in){
    mom3d_omp_lifetime();
    if(nl!=1||nr!=11)mexErrMsgTxt("Expected XYZ, four index arrays, charges, k, convention, number of threads, GPU budget and DLL.");
    if(!mxIsDouble(in[0])||mxIsComplex(in[0])||mxIsSparse(in[0])||mxGetN(in[0])!=3||mxGetM(in[0])>INT_MAX/4)mexErrMsgTxt("Invalid positions.");
    for(int j=1;j<=4;j++)if(!mxIsInt32(in[j])||mxIsSparse(in[j]))mexErrMsgTxt("Invalid group indices.");
    for(int j=6;j<=9;j++)if(!mxIsDouble(in[j])||mxGetNumberOfElements(in[j])!=1||mxIsComplex(in[j]))mexErrMsgTxt("Expected real scalar.");
    if(!mxIsChar(in[10])||!mxIsDouble(in[5])||mxIsSparse(in[5])||mxGetM(in[5])!=mxGetM(in[0])||mxGetN(in[5])<1||mxGetN(in[5])>4)mexErrMsgTxt("Invalid charges.");
    int n=(int)mxGetM(in[0]),nc=(int)mxGetN(in[5]);int ng=(int)mxGetNumberOfElements(in[2])-1,ne=(int)mxGetNumberOfElements(in[4]);
    if(!n||ng<1||(int)mxGetNumberOfElements(in[1])!=n||(int)mxGetNumberOfElements(in[3])!=ng+1)mexErrMsgTxt("Invalid grouped dimensions.");
    const int *g=(int*)mxGetData(in[1]),*o=(int*)mxGetData(in[2]),*p=(int*)mxGetData(in[3]),*a=(int*)mxGetData(in[4]);
    if(o[0]!=0||p[0]!=0||o[ng]!=n||p[ng]!=ne)mexErrMsgTxt("Invalid terminal offsets.");
    for(int i=0;i<ng;i++)if(o[i]>o[i+1]||p[i]>p[i+1])mexErrMsgTxt("Unordered offsets.");
    for(int i=0;i<n;i++)if(g[i]<0||g[i]>=ng)mexErrMsgTxt("Invalid target group.");
    for(int i=0;i<ne;i++)if(a[i]<0||a[i]>=ng)mexErrMsgTxt("Invalid interaction index.");
    const double *x=mxGetPr(in[0]),*r=mxGetPr(in[5]),*im=mxGetPi(in[5]);double k=mxGetScalar(in[6]),s=mxGetScalar(in[7]);
    std::vector<double> zero;if(!im){zero.resize((size_t)n*nc);im=zero.data();}
    out[0]=mxCreateDoubleMatrix(n,nc,mxCOMPLEX);double *yr=mxGetPr(out[0]),*yi=mxGetPi(out[0]);
    if(!mxIsEmpty(in[10])){
#ifdef _WIN32
        if(!module){char*path=mxArrayToString(in[10]);module=LoadLibraryA(path);mxFree(path);if(!module)mexErrMsgTxt("Cannot load fast interaction CUDA DLL.");mexAtExit(release);}
        typedef int(*Fn)(int,int,int,int,const double*,const int*,const int*,const int*,const int*,const double*,const double*,double*,double*,double,double,double);
        Fn f=(Fn)GetProcAddress(module,"grouped");int rc=f?f(n,nc,ng,ne,x,g,o,p,a,r,im,yr,yi,k,s,mxGetScalar(in[9])):-1;
        if(rc)mexErrMsgIdAndTxt("MoM3D:FMMGPU","Grouped CUDA application returned %d.",rc);return;
#else
        mexErrMsgTxt("The grouped CUDA binary is the Windows backend.");
#endif
    }
    int nt=(int)mxGetScalar(in[8]);if(nt<=0)nt=omp_get_max_threads();
    #pragma omp parallel for schedule(dynamic,32) num_threads(nt)
    for(int j=0;j<n;++j)grouped_row(j,n,nc,x,g,o,p,a,r,im,yr,yi,k,s);
}
