#include "mex.h"
#include "mom3d_singular_math.h"
#include <algorithm>
#include <climits>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include "omp_lifetime.h"

namespace {
using namespace m3s;
constexpr int NB=2*MP*(MP+1);
void need(bool good,const char* why){if(!good)throw std::runtime_error(why);}
bool realmat(const mxArray* a){return a&&mxIsDouble(a)&&!mxIsComplex(a)&&!mxIsSparse(a)&&mxGetNumberOfDimensions(a)==2;}
int integer(double x,int lo,int hi){
    need(x>=lo&&x<=hi&&x==std::floor(x),"Invalid integer index, order or size.");return int(x);
}
double scalar(const mxArray* a){
    need(realmat(a)&&mxGetNumberOfElements(a)==1,"Expected a real double scalar.");return mxGetScalar(a);
}
const mxArray* field(const mxArray* a,const char* name){
    need(a&&mxIsStruct(a)&&mxGetNumberOfElements(a)==1,"Expected a scalar patch/local structure.");
    const mxArray* f=mxGetField(a,0,name);need(f!=nullptr,"Missing patch/local field.");return f;
}
struct Data{
    std::vector<Patch> p;std::vector<V3> c;std::vector<Basis> b;std::vector<Job> j;std::vector<GP> g;
    std::vector<Z> out;
};
Data pack(const mxArray** in){
    Data d;
    need(mxIsCell(in[0])&&mxIsCell(in[1])&&mxIsCell(in[3])&&realmat(in[2])&&mxGetN(in[2])==7,"Invalid batch arguments.");
    size_t np=mxGetNumberOfElements(in[0]),ng=mxGetNumberOfElements(in[3]),nj=mxGetM(in[2]);
    need(np>0&&np<=INT_MAX&&np==mxGetNumberOfElements(in[1])&&ng>0&&ng<=INT_MAX&&nj>0&&nj<=INT_MAX,"Invalid batch size.");
    for(size_t v=0;v<np;++v){
        const mxArray *p=mxGetCell(in[0],v),*b=mxGetCell(in[1],v);
        const mxArray *ctrl=field(p,"ctrl"),*spec=field(b,"spec"),*sign=field(b,"sign"),*id=field(b,"id");
        int g=integer(scalar(field(p,"g")),1,MG),po=integer(scalar(field(b,"p")),1,MP);
        size_t nc=(g+1)*(g+1),nb=mxGetNumberOfElements(id);
        need(realmat(ctrl)&&mxGetM(ctrl)==nc&&mxGetN(ctrl)==3,"Invalid geometry controls.");
        need(realmat(spec)&&mxGetM(spec)==nb&&(mxGetN(spec)==3||!nb)&&realmat(sign)&&mxGetNumberOfElements(sign)==nb&&nb<=size_t(2*po*(po+1)),"Invalid local basis.");
        need(d.c.size()+nc<=INT_MAX&&d.b.size()+nb<=INT_MAX,"Batch descriptors too large.");
        d.p.push_back({g,po,int(nb),int(d.c.size()),int(d.b.size())});
        const double* x=mxGetPr(ctrl);
        for(size_t h=0;h<nc;++h){
            need(std::isfinite(x[h])&&std::isfinite(x[h+nc])&&std::isfinite(x[h+2*nc]),"Nonfinite geometry control.");
            d.c.push_back({x[h],x[h+nc],x[h+2*nc]});
        }
        x=mxGetPr(spec);
        for(size_t h=0;h<nb;++h){
            double s=mxGetPr(sign)[h];need(s==1||s==-1,"Basis sign must be +/-1.");
            d.b.push_back({integer(x[h],1,2)-1,integer(x[h+nb],0,po),integer(x[h+2*nb],0,po-1),int(s)});
        }
    }
    std::vector<int> offset,nodes;
    for(size_t v=0;v<ng;++v){
        const mxArray* r=mxGetCell(in[3],v);need(realmat(r)&&mxGetN(r)==2,"Invalid Gauss rule.");
        size_t n=mxGetM(r);need(n>0&&n<=32768&&d.g.size()+n<=INT_MAX,"Gauss rule exceeds addressable quadrature range.");
        offset.push_back(int(d.g.size()));nodes.push_back(int(n));const double* z=mxGetPr(r);
        for(size_t i=0;i<n;++i){need(z[i]>-1&&z[i]<1&&std::isfinite(z[n+i])&&z[n+i]>0,"Invalid quadrature node/weight.");d.g.push_back({z[i],z[n+i]});}
    }
    const double* x=mxGetPr(in[2]);size_t no=0;
    for(size_t v=0;v<nj;++v){
        auto val=[&](size_t col){return x[v+nj*col];};
        int a=integer(val(0),1,int(np))-1,b=integer(val(1),1,int(np))-1;
        int e1=integer(val(2),a==b?0:1,a==b?0:4),e2=integer(val(3),a==b?0:1,a==b?0:4);
        int r=integer(val(6),1,int(ng))-1;need(val(4)==nodes[r],"Inconsistent Gauss order.");
        d.j.push_back({a,b,e1,e2,nodes[r],integer(val(5),0,1),offset[r],U64(no)});
        size_t count=size_t(d.p[a].nb)*d.p[b].nb;
        need(count<=d.out.max_size()-no,"Batch result exceeds address space.");no+=count;
    }
    d.out.resize(no);return d;
}
bool cpu_pair(const Data& d,const Job& j,double k,double sig,Z* out){
    const Patch &a=d.p[j.a],&b=d.p[j.b];if(!a.nb||!b.nb)return true;
    const V3* c=d.c.data();const Basis* bs=d.b.data();const GP* g=d.g.data();
    double av[NB],ad[NB],bv[NB],bd[NB];Frame f,h;Z G;
    const double inv=1/(k*k);U64 ns=samples(j);
    if(!j.e1){
        const U64 stride=4ull*j.n*j.n;Z inner[4*NB];
        for(U64 t=0;t<ns;t+=stride){
            Params p=parameters(j,g,t);
            if(!local(a,c,bs,p.u,p.v,f,av,ad,1))return false;
            std::fill_n(inner,4*b.nb,Z{});
            for(U64 i=t;i<t+stride;++i){
                p=parameters(j,g,i);
                if(!local(b,c,bs,p.U,p.V,h,bv,bd,1)||!green(f,h,p.w,k,sig,G))return false;
                for(int v=0;v<b.nb;++v){
                    V3 tang=bs[b.bp+v].ax?h.v:h.u;double re=G.re*bv[v],im=G.im*bv[v];
                    Z* z=inner+4*v;
                    z[0].re+=re*tang.x;z[0].im+=im*tang.x;z[1].re+=re*tang.y;z[1].im+=im*tang.y;
                    z[2].re+=re*tang.z;z[2].im+=im*tang.z;z[3].re+=G.re*bd[v];z[3].im+=G.im*bd[v];
                }
            }
            for(int v=0;v<b.nb;++v){
                const Z* z=inner+4*v;
                for(int u=0;u<a.nb;++u){
                    V3 tang=bs[a.bp+u].ax?f.v:f.u;Z& dst=out[u+a.nb*v];
                    dst.re+=av[u]*(tang.x*z[0].re+tang.y*z[1].re+tang.z*z[2].re)-inv*ad[u]*z[3].re;
                    dst.im+=av[u]*(tang.x*z[0].im+tang.y*z[1].im+tang.z*z[2].im)-inv*ad[u]*z[3].im;
                }
            }
        }
    }else{
        double proj[2][NB];
        for(U64 i=0;i<ns;++i){
            Params p=parameters(j,g,i);
            if(!local(a,c,bs,p.u,p.v,f,av,ad,1)||!local(b,c,bs,p.U,p.V,h,bv,bd,1)||!green(f,h,p.w,k,sig,G))return false;
            double tangent[2][2]={{dot(f.u,h.u),dot(f.u,h.v)},{dot(f.v,h.u),dot(f.v,h.v)}};
            for(int u=0;u<a.nb;++u){int ax=bs[a.bp+u].ax;proj[0][u]=av[u]*tangent[ax][0];proj[1][u]=av[u]*tangent[ax][1];}
            for(int v=0;v<b.nb;++v){
                double* pr=proj[bs[b.bp+v].ax];double s=bv[v],dv=-inv*bd[v];Z* dst=out+a.nb*v;
                for(int u=0;u<a.nb;++u){double val=pr[u]*s+ad[u]*dv;dst[u].re+=G.re*val;dst[u].im+=G.im*val;}
            }
        }
    }
    return true;
}
#ifdef _WIN32
HMODULE gpu=nullptr;
void unload(){if(gpu)FreeLibrary(gpu);gpu=nullptr;}
#endif
void run(mxArray** result,const mxArray** in){
    Data d=pack(in);double k=scalar(in[4]),sig=scalar(in[5]),mb=scalar(in[8]);
    int threads=integer(scalar(in[6]),0,INT_MAX);
    need(k>0&&std::isfinite(k)&&(sig==1||sig==-1)&&mb>0&&std::isfinite(mb)&&mxIsChar(in[7]),"Invalid singular backend parameters.");
    bool handled=true;
    if(!mxIsEmpty(in[7])){
#ifdef _WIN32
        using Fn=int(*)(const Patch*,int,const V3*,int,const Basis*,int,const Job*,int,const GP*,int,Z*,U64,double,double,double);
        if(!gpu){char* path=mxArrayToString(in[7]);need(path!=nullptr,"Invalid CUDA library path.");gpu=LoadLibraryA(path);mxFree(path);if(gpu)mexAtExit(unload);}
        if(!gpu)handled=false;
        else{
            auto f=reinterpret_cast<Fn>(GetProcAddress(gpu,"mom3d_singular_cuda_v1"));need(f!=nullptr,"CUDA binary ABI mismatch.");
            int rc=f(d.p.data(),int(d.p.size()),d.c.data(),int(d.c.size()),d.b.data(),int(d.b.size()),d.j.data(),int(d.j.size()),
                     d.g.data(),int(d.g.size()),d.out.data(),d.out.size(),k,sig,mb);
            if(rc==-1)handled=false;else if(rc)throw std::runtime_error("Singular CUDA status "+std::to_string(rc)+" (10001: invalid geometry).");
        }
#else
        handled=false;
#endif
    }else{
        mom3d_omp_lifetime();
        int nt=std::min(int(d.j.size()),threads?threads:omp_get_max_threads()),failed=0;
        #pragma omp parallel for schedule(dynamic,1) num_threads(nt) reduction(|:failed)
        for(int i=0;i<int(d.j.size());++i){
            const Job& j=d.j[i];if(d.p[j.a].nb&&d.p[j.b].nb&&!cpu_pair(d,j,k,sig,d.out.data()+j.out))failed|=1;
        }
        need(!failed,"Degenerate geometry map or coincident Duffy quadrature points.");
    }
    result[1]=mxCreateLogicalScalar(handled);result[0]=mxCreateCellMatrix(handled?d.j.size():0,1);
    if(!handled)return;
    for(size_t l=0;l<d.j.size();++l){
        const Job& j=d.j[l];int m=d.p[j.a].nb,n=d.p[j.b].nb;
        mxArray* v=mxCreateDoubleMatrix(m,n,mxCOMPLEX);mxSetCell(result[0],l,v);
        double *re=mxGetPr(v),*im=mxGetPi(v);
        for(int y=0;y<n;++y)for(int x=0;x<m;++x){
            int i=x+y*m;Z z=d.out[j.out+i];
            if(!j.e1){Z w=d.out[j.out+y+x*m];z={(z.re+w.re)/2,(z.im+w.im)/2};}
            re[i]=z.re;im[i]=z.im;
        }
    }
}
}
void mexFunction(int nl,mxArray** out,int nr,const mxArray** in){
    if(nl!=2||nr!=9)mexErrMsgTxt("Use mom3d_singular_batch; invalid singular MEX arity.");
    try{run(out,in);}catch(const std::exception& e){mexErrMsgIdAndTxt("MoM3D:SingularNative","%s",e.what());}
}
