// Signed cylindrical Fourier coefficients m = -1,+1. All accumulation is
// independent per observation direction; shared source data are read-only.
#define NOMINMAX
#include "mex.h"
#include <vector>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <omp.h>
#ifdef _WIN32
#include <windows.h>
#endif
#define DPT_CUDA_BRIDGE
#include "direct_transport_arithmetic.hpp"
#if __has_include(<mpfr.h>)
#define BESSEL_MPFR
#include "direct_transport_mpfr.hpp"
#endif
using namespace direct_transport;
namespace {
#ifdef BESSEL_MPFR
using MP=MpReal;
using Jn=int (*)(mpfr_ptr,long,mpfr_srcptr,mpfr_rnd_t);
Jn bessel_mp=nullptr;
MP J(int n,const MP& x){MP a;bessel_mp(a.v,n,x.v,MPFR_RNDN);return a;}
MP square_root(const MP& x){MP a;mp_api->sqrt(a.v,x.v,MPFR_RNDN);return a;}
#endif
double J(int n,double x){
#ifdef _MSC_VER
    return _jn(n,x);
#else
    return std::cyl_bessel_j(double(n),x);
#endif
}
double square_root(double x){return std::sqrt(x);}
template<class R>struct Z{
    R x,y;
    Z(R a=0,R b=0):x(a),y(b){}
    Z operator+(const Z& b)const{return {x+b.x,y+b.y};}
    Z operator-(const Z& b)const{return {x-b.x,y-b.y};}
    Z operator*(const R& b)const{return {x*b,y*b};}
    Z operator*(const Z& b)const{return {x*b.x-y*b.y,x*b.y+y*b.x};}
};
Z<double> wave(double x){return {std::cos(x),std::sin(x)};}
template<class R>R read(const Input& p,int i,bool imag=false);
#ifdef BESSEL_MPFR
Z<MP> wave(const MP& x){MP a,b;mp_api->cos(a.v,x.v,MPFR_RNDN);mp_api->sin(b.v,x.v,MPFR_RNDN);return {a,b};}
template<>MP read<MP>(const Input& p,int i,bool imag){
    auto a=load_real<MP>(p,i,imag);return Ops<MP>::shift(a.m,static_cast<int>(a.e));
}
void put(Output& p,int i,Z<MP> a){
    store_real(Scaled<MP>(a.x,0),p,i,false);store_real(Scaled<MP>(a.y,0),p,i,true);
}
#endif
template<>double read<double>(const Input& p,int i,bool imag){
    return std::ldexp(imag?p.i[i]:p.r[i],int(imag?p.ie[i]:p.re[i]));
}
void put(Output& p,int i,Z<double> a){p.r[i]=a.x;p.i[i]=a.y;}
template<class R>struct Ring{R r=0,z=0;Z<R> j[2][3];};
template<class R>void solve(const Input* in,Output& out,int ns,int nt,int nr,const double* id,int workers,bool pattern){
    using C=Z<R>;
    std::vector<Ring<R>> rings(nr);
    const R k=read<R>(in[4],0),f=read<R>(in[5],0),mu=read<R>(in[6],0),eta=read<R>(in[7],0);
    const R radius=read<R>(in[8],0);
    for(int q=0;q<ns;++q){
        auto& g=rings[int(id[q])-1];
        R x=read<R>(in[0],q),y=read<R>(in[0],q+ns);
        g.z=read<R>(in[0],q+2*ns);g.r=square_root(x*x+y*y);
        R c=x/g.r,s=y/g.r,w=read<R>(in[2],q);
        C a[3];
        for(int i=0;i<3;++i)a[i]={read<R>(in[1],q+i*ns),read<R>(in[1],q+i*ns,true)};
        for(int h=0;h<2;++h){
            C phase=C(c,h==0?s:-s)*w;
            auto& v=g.j[h];
            v[0]=v[0]+phase*(a[0]*c+a[1]*s);
            v[1]=v[1]+phase*(a[1]*c-a[0]*s);
            v[2]=v[2]+phase*a[2];
        }
    }
    C gain(0,-f*mu/R(2));
    if(!pattern)gain=gain*wave(-k*radius)*(R(1)/radius);
    #pragma omp parallel num_threads(workers)
    {
        #pragma omp for schedule(static)
        for(int q=0;q<nt;++q){
            R x=read<R>(in[3],q),y=read<R>(in[3],q+nt),z=read<R>(in[3],q+2*nt);
            R len=square_root(x*x+y*y+z*z);
            x=x/len;y=y/len;z=z/len;
            R xy=square_root(x*x+y*y),c=1,s=0;
            if(!(xy==R(0))){c=x/xy;s=y/xy;}
            C X,Y,Z0;
            for(const auto& g:rings){
                R arg=k*xy*g.r;
                R j0=J(0,arg),j1=J(1,arg),j2=J(2,arg);
                R a=(j0-j2)*R(.5),b=(j0+j2)*R(.5);
                C W=wave(k*z*g.z);
                for(int h=0;h<2;++h){
                    auto& v=g.j[h];C az(c,h==0?-s:s),B(0,h==0?-b:b),F=W*az;
                    X=X+F*(v[0]*a-B*v[1]);
                    Y=Y+F*(B*v[0]+v[1]*a);
                    Z0=Z0+F*C(0,j1)*v[2];
                }
            }
            C u=X*c-Y*s,v=X*s+Y*c,d=u*x+v*y+Z0*z;
            C ex=gain*(u-d*x),ey=gain*(v-d*y),ez=gain*(Z0-d*z);
            put(out,q+6*nt,C(x));put(out,q+7*nt,C(y));put(out,q+8*nt,C(z));
            put(out,q,ex);put(out,q+nt,ey);put(out,q+2*nt,ez);
            put(out,q+3*nt,(ez*y-ey*z)*(R(1)/eta));
            put(out,q+4*nt,(ex*z-ez*x)*(R(1)/eta));
            put(out,q+5*nt,(ey*x-ex*y)*(R(1)/eta));
        }
#ifdef BESSEL_MPFR
        if(mp_api)mp_api->free_cache(MPFR_FREE_LOCAL_CACHE);
#endif
    }
}
void check(bool v){if(!v)throw std::runtime_error("Invalid Bessel transport input.");}
void numeric(const mxArray* a){check(a&&mxIsDouble(a)&&!mxIsComplex(a)&&!mxIsSparse(a));}
}
void mexFunction(int nl,mxArray** out,int n,const mxArray** a){
    try{
        check(n==4&&nl==4&&mxIsCell(a[0])&&mxGetNumberOfElements(a[0])==9);
        numeric(a[1]);numeric(a[2]);check(mxGetNumberOfElements(a[2])==6);
        const double* sizes=mxGetPr(a[2]);
        for(int i=0;i<6;++i)check(std::isfinite(sizes[i])&&sizes[i]==floor(sizes[i])&&sizes[i]>=0&&sizes[i]<1e8);
        int ns=int(sizes[0]),nt=int(sizes[1]),nr=int(sizes[2]),bits=int(sizes[3]),workers=int(sizes[4]);
        check(ns>0&&nt>0&&nr>0&&nr<=ns&&bits<=65536&&workers<=1024&&mxGetNumberOfElements(a[1])==ns);
        const double* id=mxGetPr(a[1]);
        for(int q=0;q<ns;++q)check(id[q]>=1&&id[q]<=nr&&floor(id[q])==id[q]);
        Input in[9];int lengths[]={3*ns,3*ns,ns,3*nt,1,1,1,1,1};
        for(int q=0;q<9;++q){
            auto v=mxGetCell(a[0],q);numeric(v);
            check(mxGetM(v)==lengths[q]&&mxGetN(v)%4==0&&mxGetN(v)>0&&mxGetN(v)<=4*1237);
            int limbs=int(mxGetN(v)/4);long long count=1LL*lengths[q]*limbs;
            const double* d=mxGetPr(v);
            in[q]={d,d+count,d+2*count,d+3*count,lengths[q],limbs};
        }
        int limbs=bits?(bits+52)/53:1;
        for(int i=0;i<4;++i)out[i]=mxCreateDoubleMatrix(9*nt,limbs,mxREAL);
        Output result{mxGetPr(out[0]),mxGetPr(out[1]),mxGetPr(out[2]),mxGetPr(out[3]),9*nt,limbs};
#ifdef _WIN32
        static const bool pinned=[](){
            HMODULE handle=nullptr;
            return GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS|GET_MODULE_HANDLE_EX_FLAG_PIN,
                reinterpret_cast<LPCSTR>(&omp_get_max_threads),&handle)!=0;
        }();
        check(pinned);
#endif
        workers=std::min(nt,workers?workers:omp_get_max_threads());
        if(!bits){solve<double>(in,result,ns,nt,nr,id,workers,sizes[5]!=0);return;}
#ifdef BESSEL_MPFR
        char* path=mxArrayToString(a[3]);check(path!=nullptr);
        std::string dir(path);mxFree(path);
        MpfrApi runtime(dir);
#ifdef _WIN32
        auto lib=LoadLibraryExA((dir+"/libmpfr-6.dll").c_str(),nullptr,LOAD_WITH_ALTERED_SEARCH_PATH);
        check(lib!=nullptr);
        bessel_mp=reinterpret_cast<Jn>(GetProcAddress(lib,"mpfr_jn"));FreeLibrary(lib);
#else
        auto lib=dlopen("libmpfr.so.6",RTLD_NOW|RTLD_LOCAL);
        if(!lib)lib=dlopen("libmpfr.dylib",RTLD_NOW|RTLD_LOCAL);
        check(lib!=nullptr);bessel_mp=reinterpret_cast<Jn>(dlsym(lib,"mpfr_jn"));dlclose(lib);
#endif
        check(bessel_mp!=nullptr);
        mp_api=&runtime;mp_bits=bits;
        solve<MP>(in,result,ns,nt,nr,id,workers,sizes[5]!=0);
        mp_api=nullptr;
#else
        throw std::runtime_error("Rebuild with the MPFR headers and runtime for extended precision.");
#endif
    }catch(const std::exception& e){
#ifdef BESSEL_MPFR
        mp_api=nullptr;
#endif
        mexErrMsgIdAndTxt("Bessel:Native","%s",e.what());
    }
}
