#include "mex.h"
#include <algorithm>
#include <cmath>
#include <climits>
#include <omp.h>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif
#include "../../mom3d_legendre/native/omp_lifetime.h"
// Columns: direction, physical load, box. Target tiles do not share writes.
void mexFunction(int nl,mxArray **out,int nr,const mxArray **in){
    mom3d_omp_lifetime();
    if(nl!=1||nr!=6)mexErrMsgTxt("Expected spectra, translations, CSR list and thread count.");
    for(int j=0;j<2;j++)if(!mxIsDouble(in[j])||mxIsSparse(in[j]))mexErrMsgTxt("Expected full double matrices.");
    for(int j=2;j<5;j++)if(!mxIsInt32(in[j])||mxIsSparse(in[j]))mexErrMsgTxt("Expected int32 indices.");
    if(!mxIsDouble(in[5])||mxGetNumberOfElements(in[5])!=1)mexErrMsgTxt("Invalid number of workers.");
    const mwSize *dims=mxGetDimensions(in[0]);int nd=(int)dims[0],nc=(int)dims[1];
    int nb=mxGetNumberOfDimensions(in[0])>2?(int)dims[2]:1,nt=(int)mxGetN(in[1]),ne=(int)mxGetNumberOfElements(in[3]);
    if(nd<1||nc<1||nc>4||nb<1||mxGetNumberOfDimensions(in[0])>3||mxGetM(in[1])!=(mwSize)nd||
       mxGetNumberOfElements(in[2])!=(mwSize)nb+1||mxGetNumberOfElements(in[4])!=(mwSize)ne)mexErrMsgTxt("Invalid wave array dimensions.");
    const int *p=(int*)mxGetData(in[2]),*s=(int*)mxGetData(in[3]),*t=(int*)mxGetData(in[4]);
    if(p[0]!=0||p[nb]!=ne)mexErrMsgTxt("Invalid row offsets.");
    for(int i=0;i<nb;i++)if(p[i]>p[i+1])mexErrMsgTxt("Unsorted row offsets.");
    for(int i=0;i<ne;i++)if(s[i]<0||s[i]>=nb||t[i]<0||t[i]>=nt)mexErrMsgTxt("Invalid source or translation index.");
    const double *ar=mxGetPr(in[0]),*ai=mxGetPi(in[0]),*br=mxGetPr(in[1]),*bi=mxGetPi(in[1]);
    mwSize shape[]={(mwSize)nd,(mwSize)nc,(mwSize)nb};out[0]=mxCreateNumericArray(3,shape,mxDOUBLE_CLASS,mxCOMPLEX);
    double *yr=mxGetPr(out[0]),*yi=mxGetPi(out[0]);int nw=(int)mxGetScalar(in[5]);if(nw<1)nw=omp_get_max_threads();
    const int tile=128,tiles=(nd+tile-1)/tile;
    #pragma omp parallel for schedule(dynamic,4) num_threads(nw)
    for(int j=0;j<nb*tiles;j++){
        int box=j/tiles,q0=(j%tiles)*tile,qn=std::min(nd-q0,tile);
        for(int e=p[box];e<p[box+1];e++){
            size_t tr=(size_t)t[e]*nd+q0;
            for(int c=0;c<nc;c++){
                size_t src=((size_t)s[e]*nc+c)*nd+q0,dst=((size_t)box*nc+c)*nd+q0;
                for(int q=0;q<qn;q++){
                    double a=ar[src+q],b=ai?ai[src+q]:0.,r=br[tr+q],i=bi?bi[tr+q]:0.;
                    yr[dst+q]+=r*a-i*b;yi[dst+q]+=r*b+i*a;
                }
            }
        }
    }
}
