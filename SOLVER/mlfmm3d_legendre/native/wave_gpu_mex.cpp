#include "mex.h"
#define NOMINMAX
#include <windows.h>
#include <map>
#include <vector>
#include <string>
#include <cmath>
#include <climits>
#include "wave_gpu.h"
typedef int(*Create)(void**,const WLevel*,int,double,size_t*,int*);
typedef int(*Apply)(void*,int,const double*,const double*,double*,double*);
typedef void(*Drop)(void*);
struct Owner{void*h;int nd,b;};
static HMODULE lib=nullptr;static Create makePlan=nullptr;static Apply evaluate=nullptr;static Drop drop=nullptr;
static std::map<unsigned,Owner>plans;static unsigned seq=0;
static void clearPlans(){for(auto&f:plans)drop(f.second.h);plans.clear();if(lib){FreeLibrary(lib);lib=nullptr;}}
static void need(bool ok){if(!ok)mexErrMsgTxt("Invalid wave plan, indices, spectra or command.");}
static double scalar(const mxArray*a){need(a&&mxIsDouble(a)&&!mxIsSparse(a)&&!mxIsComplex(a)&&mxGetNumberOfElements(a)==1);return mxGetScalar(a);}
static const mxArray* item(const mxArray*a,int j){need(a&&mxIsCell(a)&&mxGetNumberOfElements(a)>(size_t)j);const mxArray*b=mxGetCell(a,j);need(b!=nullptr);return b;}
static const int* ints(const mxArray*a,size_t n){need(a&&mxIsInt32(a)&&!mxIsSparse(a)&&mxGetNumberOfElements(a)==n);return (const int*)mxGetData(a);}
static void range(const int*x,int n,int lo,int hi){for(int j=0;j<n;j++)need(x[j]>=lo&&x[j]<hi);}
static void csr(const int*r,int n,int ne){need(r[0]==0&&r[n]==ne);for(int j=0;j<n;j++)need(r[j]<=r[j+1]);}
static WStencil stencil(const mxArray*s,int rows,int cols){
    WStencil v{};const mxArray*val=item(s,2);v.rows=rows;v.nz=(int)mxGetNumberOfElements(val);
    need(mxIsDouble(val)&&!mxIsComplex(val)&&!mxIsSparse(val));v.val=mxGetPr(val);
    v.row=ints(item(s,0),rows+1);v.col=ints(item(s,1),v.nz);csr(v.row,rows,v.nz);range(v.col,v.nz,0,cols);return v;
}
void mexFunction(int nl,mxArray **out,int nr,const mxArray **in){
    char name[16]={};need(nr>=2&&mxIsChar(in[0]));mxGetString(in[0],name,sizeof(name));std::string op(name);
    if(op=="create"){
        need(nl==3&&nr==4&&mxIsCell(in[1])&&mxIsChar(in[3]));double mb=scalar(in[2]);need(mb>0&&std::isfinite(mb));
        if(!lib){char*path=mxArrayToString(in[3]);lib=LoadLibraryA(path);mxFree(path);if(!lib)mexErrMsgTxt("Cannot load wave CUDA library.");
            makePlan=(Create)GetProcAddress(lib,"wave_new");drop=(Drop)GetProcAddress(lib,"wave_drop");evaluate=(Apply)GetProcAddress(lib,"wave_eval");
            if(!makePlan||!drop||!evaluate){FreeLibrary(lib);lib=nullptr;mexErrMsgTxt("Invalid wave CUDA library.");}mexAtExit(clearPlans);}
        int levels=(int)mxGetNumberOfElements(in[1]);need(levels>0&&levels<=21);std::vector<WLevel>v(levels);
        for(int l=0;l<levels;l++){
            auto c=item(in[1],l);auto &a=v[l];a.n=(int)scalar(item(c,0));need(a.n>=2&&a.n<=16384);
            int nd=2*a.n*a.n;a.b=(int)mxGetNumberOfElements(item(c,1))-1;a.e=(int)mxGetNumberOfElements(item(c,2));need(a.b>=1);
            a.row=ints(item(c,1),a.b+1);a.src=ints(item(c,2),a.e);a.tr=ints(item(c,3),a.e);csr(a.row,a.b,a.e);range(a.src,a.e,0,a.b);
            auto tr=item(c,4);a.t=(int)mxGetN(tr);need(mxIsDouble(tr)&&!mxIsSparse(tr)&&mxGetM(tr)==(size_t)nd&&(!a.t||mxIsComplex(tr)));
            a.ar=mxGetPr(tr);a.ai=mxGetPi(tr);range(a.tr,a.e,0,a.t);
            if(l){int N=v[l-1].n,nb=v[l-1].b;a.par=ints(item(c,5),a.b);a.oct=ints(item(c,6),a.b);a.kids=ints(item(c,7),8*nb);
                range(a.par,a.b,0,nb);range(a.oct,a.b,0,8);range(a.kids,8*nb,-1,a.b);
                for(int j=0;j<a.b;j++)need(a.kids[a.oct[j]+8*a.par[j]]==j);
                auto sh=item(c,8);need(mxIsDouble(sh)&&!mxIsSparse(sh)&&mxIsComplex(sh)&&mxGetNumberOfElements(sh)==16ull*N*N);a.sr=mxGetPr(sh);a.si=mxGetPi(sh);
                a.ph=stencil(item(c,9),2*N,2*a.n);a.th=stencil(item(c,10),N,2*a.n);
                a.pt=stencil(item(c,11),2*a.n,2*N);a.tt=stencil(item(c,12),a.n,2*N);}
        }
        void*h=nullptr;size_t bytes=0;int batch=0;int rc=makePlan(&h,v.data(),levels,mb,&bytes,&batch);
        if(rc)mexErrMsgIdAndTxt("MoM3D:WaveCUDA","Wave planning failed (CUDA %d, budget %.0f MiB).",rc,mb);
        unsigned id=++seq;plans[id]={h,2*v.back().n*v.back().n,v.back().b};out[0]=mxCreateDoubleScalar(id);
        out[1]=mxCreateDoubleScalar((double)bytes);out[2]=mxCreateDoubleScalar(batch);return;
    }
    unsigned id=(unsigned)scalar(in[1]);auto it=plans.find(id);
    if(op=="drop"){need(nl==0&&nr==2);if(it!=plans.end()){drop(it->second.h);plans.erase(it);}return;}
    need(op=="apply"&&nr==3&&nl==1&&it!=plans.end());auto&a=it->second;auto q=in[2];auto dim=mxGetDimensions(q);
    need(mxIsDouble(q)&&!mxIsSparse(q)&&mxGetNumberOfDimensions(q)<=3&&dim[0]==(size_t)a.nd&&dim[1]>=1&&dim[1]<=4&&
        mxGetNumberOfElements(q)==(size_t)a.nd*a.b*dim[1]);mwSize shape[]={(mwSize)a.nd,dim[1],(mwSize)a.b};
    out[0]=mxCreateNumericArray(3,shape,mxDOUBLE_CLASS,mxCOMPLEX);
    int rc=evaluate(a.h,(int)dim[1],mxGetPr(q),mxGetPi(q),mxGetPr(out[0]),mxGetPi(out[0]));
    if(rc)mexErrMsgIdAndTxt("MoM3D:WaveCUDA","Wave evaluation failed (CUDA %d).",rc);
}
