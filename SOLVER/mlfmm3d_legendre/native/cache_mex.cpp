#include "mex.h"
#include <vector>
#include <map>
#include <memory>
#include <string>
#include <algorithm>
#include <climits>
#include <omp.h>
#include "cache_kernel.h"
#ifdef _WIN32
#include <windows.h>
typedef int(*Create)(void**,int,int,int,const double*,const int*,const int*,const int*,const int*,const size_t*,double,double,double,double,size_t*);
typedef int(*Apply)(void*,int,const double*,const double*,double*,double*);
typedef void(*Drop)(void*);
static HMODULE gpu=nullptr;static Create makeDev=nullptr;static Apply evalDev=nullptr;static Drop dropDev=nullptr;
#endif
#include "../../mom3d_legendre/native/omp_lifetime.h"
struct Plan{int n=0,nt=0;double k=0,s=0;size_t kept=0;std::vector<double>x;std::vector<int>g,o,p,a;std::vector<size_t>base;std::vector<PairG>c;void*dev=nullptr;
    ~Plan(){
#ifdef _WIN32
        if(dev&&dropDev)dropDev(dev);
#endif
    }};
static std::map<unsigned,std::unique_ptr<Plan>> plans;static unsigned sequence=0;
static void clearAll(){plans.clear();
#ifdef _WIN32
    if(gpu){FreeLibrary(gpu);gpu=nullptr;}
#endif
}
static double num(const mxArray*a){if(!mxIsDouble(a)||mxIsSparse(a)||mxIsComplex(a)||mxGetNumberOfElements(a)!=1)mexErrMsgTxt("Expected scalar.");return mxGetScalar(a);}
static void run(int nl,mxArray**out,int nr,const mxArray**in){
    char op[20]={};if(nr<1||!mxIsChar(in[0]))mexErrMsgTxt("Cache command required.");mxGetString(in[0],op,sizeof(op));
    if(std::string(op)=="status"&&nl==1&&nr==1){size_t bytes=0;for(auto& it:plans)bytes+=16*it.second->kept;
        out[0]=mxCreateDoubleMatrix(1,2,mxREAL);double*v=mxGetPr(out[0]);v[0]=plans.size();v[1]=bytes;return;}
    if(nr<2)mexErrMsgTxt("Cache plan ID required.");
    if(std::string(op)=="create"){
        if(nl!=2||nr!=12||!mxIsDouble(in[1])||mxIsComplex(in[1])||mxIsSparse(in[1])||mxGetN(in[1])!=3||mxGetM(in[1])>INT_MAX/4||!mxIsChar(in[11]))mexErrMsgTxt("Invalid cache arguments.");
        for(int j=2;j<=5;j++)if(!mxIsInt32(in[j])||mxIsSparse(in[j]))mexErrMsgTxt("Invalid grouped indices.");
        int n=(int)mxGetM(in[1]),ng=(int)mxGetNumberOfElements(in[3])-1,ne=(int)mxGetNumberOfElements(in[5]);if(n<1||ng<1||(int)mxGetNumberOfElements(in[2])!=n||(int)mxGetNumberOfElements(in[4])!=ng+1)mexErrMsgTxt("Invalid group dimensions.");
        const int*g=(int*)mxGetData(in[2]),*o=(int*)mxGetData(in[3]),*p=(int*)mxGetData(in[4]),*a=(int*)mxGetData(in[5]);const double*x=mxGetPr(in[1]);
        if(o[0]!=0||p[0]!=0||o[ng]!=n||p[ng]!=ne)mexErrMsgTxt("Invalid grouped offsets.");
        for(int h=0;h<ng;h++)if(o[h]>o[h+1]||p[h]>p[h+1])mexErrMsgTxt("Unordered offsets.");
        for(int j=0;j<ne;j++)if(a[j]<0||a[j]>=ng)mexErrMsgTxt("Invalid source group.");
        for(int r=0;r<n;r++)if(g[r]<0||g[r]>=ng)mexErrMsgTxt("Invalid target group.");
        double k=num(in[6]),s=num(in[7]),cap=num(in[10]),budget=num(in[9]);int nt=(int)num(in[8]);if(nt<1)nt=omp_get_max_threads();
        if(!std::isfinite(cap)||cap<0||!std::isfinite(budget)||budget<=0)mexErrMsgTxt("Invalid cache budget.");
        std::unique_ptr<Plan> h(new Plan);h->n=n;h->nt=nt;h->s=s;h->k=k;h->base.resize(n+1);std::vector<size_t>cnt(ng);
        for(int t=0;t<ng;t++)for(int e=p[t];e<p[t+1];e++)cnt[t]+=(size_t)(o[a[e]+1]-o[a[e]]);
        for(int r=0;r<n;r++)h->base[r+1]=h->base[r]+cnt[g[r]];
        if(!mxIsEmpty(in[11])){
#ifdef _WIN32
            if(!gpu){char*name=mxArrayToString(in[11]);gpu=LoadLibraryA(name);mxFree(name);
                if(gpu){makeDev=(Create)GetProcAddress(gpu,"cache_new");evalDev=(Apply)GetProcAddress(gpu,"cache_eval");dropDev=(Drop)GetProcAddress(gpu,"cache_drop");}}
            if(!makeDev||!evalDev||!dropDev)mexErrMsgTxt("Cannot load CUDA cache implementation.");
            int rc=makeDev(&h->dev,n,ng,ne,x,g,o,p,a,h->base.data(),k,s,budget,cap,&h->kept);
            if(rc){h.reset();mexErrMsgIdAndTxt("MoM3D:CacheCUDA","CUDA cache creation status %d.",rc);}
#else
            mexErrMsgTxt("Windows GPU cache only.");
#endif
        }else{
            h->kept=(std::min)(h->base[n],(size_t)(cap*1048576/sizeof(PairG)));h->x.assign(x,x+3ull*n);h->g.assign(g,g+n);h->o.assign(o,o+ng+1);h->p.assign(p,p+ng+1);h->a.assign(a,a+ne);h->c.resize(h->kept);
            #pragma omp parallel for schedule(dynamic,32) num_threads(nt)
            for(int r=0;r<n;r++)cache_row<true>(r,n,0,x,g,o,p,a,h->base.data(),h->c.data(),h->kept,nullptr,nullptr,nullptr,nullptr,k,s);
        }
        if(sequence==0)mexAtExit(clearAll);unsigned id=++sequence;out[0]=mxCreateDoubleScalar(id);out[1]=mxCreateDoubleScalar(16.*h->kept);plans[id]=std::move(h);return;
    }
    double id=num(in[1]);auto it=plans.find((unsigned)id);
    if(std::string(op)=="drop"&&nr==2&&nl==0){if(it!=plans.end())plans.erase(it);return;}
    if(std::string(op)!="apply"||it==plans.end()||nr!=3||nl!=1)mexErrMsgTxt("Invalid cache operation or expired plan.");
    Plan&h=*it->second;const mxArray*q=in[2];if(!mxIsDouble(q)||mxIsSparse(q)||(int)mxGetM(q)!=h.n||mxGetN(q)<1||mxGetN(q)>4)mexErrMsgTxt("Invalid charge columns.");
    const double*qr=mxGetPr(q),*qi=mxGetPi(q);std::vector<double>zero;int nc=(int)mxGetN(q);if(!qi){zero.resize((size_t)h.n*nc);qi=zero.data();}
    out[0]=mxCreateDoubleMatrix(h.n,nc,mxCOMPLEX);double*y=mxGetPr(out[0]),*z=mxGetPi(out[0]);
#ifdef _WIN32
    if(h.dev){int rc=evalDev(h.dev,nc,qr,qi,y,z);if(rc)mexErrMsgIdAndTxt("MoM3D:CacheCUDA","CUDA matvec status %d.",rc);return;}
#endif
    int nt=h.nt;
    #pragma omp parallel for schedule(dynamic,32) num_threads(nt)
    for(int r=0;r<h.n;r++)cache_row<false>(r,h.n,nc,h.x.data(),h.g.data(),h.o.data(),h.p.data(),h.a.data(),h.base.data(),h.c.data(),h.kept,qr,qi,y,z,h.k,h.s);
}
void mexFunction(int nl,mxArray**out,int nr,const mxArray**in){mom3d_omp_lifetime();try{run(nl,out,nr,in);}catch(const std::bad_alloc&){mexErrMsgTxt("Cannot allocate the requested cache within available host RAM.");}}
