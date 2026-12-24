#pragma once
#include <cmath>
#include <cstddef>
#include <limits>
#ifdef __CUDACC__
#define GAUSSIAN_SCALED_HD __host__ __device__
#else
#define GAUSSIAN_SCALED_HD
#ifndef GAUSSIAN_SCALED_CUDA_BRIDGE
#include <qd/dd_real.h>
#include <qd/qd_real.h>
#endif
#endif

namespace drd_gaussian_scaled {
#ifndef __CUDACC__
using std::isfinite;
#endif
template<class R> struct Ops;
#ifdef __CUDACC__
// The CUDA expansions retain the existing error-free sum/product arithmetic.
template<int L> struct Expansion {
    double x[L];
    GAUSSIAN_SCALED_HD Expansion(double v=0) { x[0]=v; for(int j=1;j<L;++j)x[j]=0; }
    GAUSSIAN_SCALED_HD void term(double t) {
        for(int j=0;j<L;++j) {
            double s=x[j]+t, bv=s-x[j]; t=(x[j]-(s-bv))+(t-bv); x[j]=s;
        }
    }
    GAUSSIAN_SCALED_HD void distill() {
        for(int pass=0;pass<L;++pass) for(int j=0;j<L-1;++j) {
            double a=x[j],b=x[j+1],s=a+b,bv=s-a;
            x[j]=s; x[j+1]=(a-(s-bv))+(b-bv);
        }
    }
    GAUSSIAN_SCALED_HD friend Expansion operator+(Expansion a,const Expansion& b) {
        for(int j=0;j<L;++j)a.term(b.x[j]); a.distill(); return a;
    }
    GAUSSIAN_SCALED_HD friend Expansion operator-(Expansion a) {
        for(int j=0;j<L;++j)a.x[j]=-a.x[j]; return a;
    }
    GAUSSIAN_SCALED_HD friend Expansion operator-(Expansion a,const Expansion& b) {return a+(-b);}
    GAUSSIAN_SCALED_HD friend Expansion operator*(const Expansion& a,const Expansion& b) {
        Expansion r;
        for(int j=0;j<L;++j)for(int k=0;k<L;++k) {
            double p=a.x[j]*b.x[k]; r.term(p); r.term(fma(a.x[j],b.x[k],-p));
        }
        r.distill(); return r;
    }
    GAUSSIAN_SCALED_HD friend Expansion operator/(Expansion a,const Expansion& b) {
        Expansion r;
        for(int j=0;j<L+1;++j) { Expansion q(a.x[0]/b.x[0]); r=r+q; a=a-q*b; }
        return r;
    }
    GAUSSIAN_SCALED_HD friend bool operator==(const Expansion& a,const Expansion& b) {
        for(int j=0;j<L;++j)if(a.x[j]!=b.x[j])return false; return true;
    }
};
template<int L> struct Ops<Expansion<L>> {
    GAUSSIAN_SCALED_HD static double value(const Expansion<L>& a) {return a.x[0];}
    GAUSSIAN_SCALED_HD static Expansion<L> shift(Expansion<L> a,int e) {for(int j=0;j<L;++j)a.x[j]=ldexp(a.x[j],e);return a;}
    GAUSSIAN_SCALED_HD static double limb(const Expansion<L>& a,int j) {return a.x[j];}
    GAUSSIAN_SCALED_HD static Expansion<L> pi2() {
        const double p[4]={1.570796326794896558,6.123233995736766036e-17,-1.497384904859169833e-33,5.562271104316826408e-50};
        Expansion<L> a;for(int j=0;j<L;++j)a.x[j]=p[j];return a;
    }
    GAUSSIAN_SCALED_HD static int count(){return L;}
};
#elif !defined(GAUSSIAN_SCALED_CUDA_BRIDGE)
template<> struct Ops<dd_real> {
    static double value(const dd_real& a){return a.x[0];}
    static dd_real shift(const dd_real& a,int e){return ldexp(a,e);}
    static double limb(const dd_real& a,int j){return a.x[j];}
    static dd_real pi2(){return dd_real::_pi2;}
    static int count(){return 2;}
};
template<> struct Ops<qd_real> {
    static double value(const qd_real& a){return a.x[0];}
    static qd_real shift(const qd_real& a,int e){return ldexp(a,e);}
    static double limb(const qd_real& a,int j){return a.x[j];}
    static qd_real pi2(){return qd_real::_pi2;}
    static int count(){return 4;}
};
#endif
template<> struct Ops<double> {
    GAUSSIAN_SCALED_HD static double value(double a){return a;}
    GAUSSIAN_SCALED_HD static double shift(double a,int e){return ldexp(a,e);}
    GAUSSIAN_SCALED_HD static double limb(double a,int){return a;}
    GAUSSIAN_SCALED_HD static double pi2(){return 1.570796326794896558;}
    GAUSSIAN_SCALED_HD static int count(){return 1;}
};

template<class R> GAUSSIAN_SCALED_HD int normal_shift(const R& a) {
    int shift=0;frexp(fabs(Ops<R>::value(a)),&shift);return shift;
}
template<class R> struct Scaled {
    R m; long long e;
    GAUSSIAN_SCALED_HD Scaled(double v=0):m(v),e(0){normalize();}
    GAUSSIAN_SCALED_HD Scaled(const R& v,long long exponent):m(v),e(exponent){normalize();}
    GAUSSIAN_SCALED_HD void normalize() {
        if(m==R(0)){e=0;return;}
        int shift=normal_shift(m);m=Ops<R>::shift(m,-shift);e+=shift;
    }
    GAUSSIAN_SCALED_HD bool zero()const{return m==R(0);}
};
template<class R> GAUSSIAN_SCALED_HD Scaled<R> operator+(Scaled<R> a,Scaled<R> b) {
    if(a.zero())return b;if(b.zero())return a;
    if(a.e<b.e){Scaled<R> t=a;a=b;b=t;}
    long long d=a.e-b.e;
    long long limit=53LL*Ops<R>::count()+8;if(limit<1074)limit=1074;
    if(d>limit)return a;
    return Scaled<R>(a.m+Ops<R>::shift(b.m,-static_cast<int>(d)),a.e);
}
template<class R> GAUSSIAN_SCALED_HD Scaled<R> operator-(Scaled<R> a){a.m=-a.m;return a;}
template<class R> GAUSSIAN_SCALED_HD Scaled<R> operator-(Scaled<R> a,Scaled<R> b){return a+(-b);}
template<class R> GAUSSIAN_SCALED_HD Scaled<R> operator*(const Scaled<R>& a,const Scaled<R>& b) {
    return Scaled<R>(a.m*b.m,a.e+b.e);
}
template<class R> GAUSSIAN_SCALED_HD Scaled<R> operator/(const Scaled<R>& a,const Scaled<R>& b) {
    return Scaled<R>(a.m/b.m,a.e-b.e);
}
template<class R> GAUSSIAN_SCALED_HD Scaled<R> root(Scaled<R> a) {
    if(a.zero())return a;
    long long e=a.e; if(e%2!=0)--e;
    R m=Ops<R>::shift(a.m,static_cast<int>(a.e-e));
    R y(::sqrt(Ops<R>::value(m)));
    for(int j=0;j<5;++j)y=(y+m/y)*R(0.5);
    return Scaled<R>(y,e/2);
}
template<class R> struct Complex {Scaled<R> r,i;};
template<class R> GAUSSIAN_SCALED_HD Complex<R> operator+(const Complex<R>& a,const Complex<R>& b){return {a.r+b.r,a.i+b.i};}
template<class R> GAUSSIAN_SCALED_HD Complex<R> operator-(const Complex<R>& a,const Complex<R>& b){return {a.r-b.r,a.i-b.i};}
template<class R> GAUSSIAN_SCALED_HD Complex<R> operator*(const Complex<R>& a,const Complex<R>& b){return {a.r*b.r-a.i*b.i,a.r*b.i+a.i*b.r};}
template<class R> GAUSSIAN_SCALED_HD Complex<R> operator*(const Complex<R>& a,const Scaled<R>& b){return {a.r*b,a.i*b};}
template<class R> GAUSSIAN_SCALED_HD Complex<R> cis(Scaled<R> a) {
    if(a.zero())return {Scaled<R>(1),Scaled<R>(0)};
    double approx=ldexp(Ops<R>::value(a.m),static_cast<int>(a.e));
    if(!isfinite(approx) || fabs(approx)>1099511627776.0)
        return {Scaled<R>(NAN),Scaled<R>(NAN)};
    if(Ops<R>::count()==1) {
        if(a.e < -40)return {Scaled<R>(1),a};
        return {Scaled<R>(::cos(approx)),Scaled<R>(::sin(approx))};
    }
    if(a.e < -(53*Ops<R>::count()/2+8))return {Scaled<R>(1),a};
    const long long quadrant=llrint(approx/1.570796326794896558);
    const R angle=Ops<R>::shift(a.m,static_cast<int>(a.e));
    const R t=angle-Ops<R>::pi2()*R(static_cast<double>(quadrant));
    const R t2=-(t*t);
    R s=t,st=t,c(1),ct(1);
    for(int j=1;j<=18+12*Ops<R>::count();++j) {
        st=st*t2/R(double((2*j)*(2*j+1)));
        ct=ct*t2/R(double((2*j-1)*(2*j)));
        s=s+st;c=c+ct;
    }
    const int q=static_cast<int>((quadrant%4+4)%4);
    if(q==1)return {Scaled<R>(-s,0),Scaled<R>(c,0)};
    if(q==2)return {Scaled<R>(-c,0),Scaled<R>(-s,0)};
    if(q==3)return {Scaled<R>(s,0),Scaled<R>(-c,0)};
    return {Scaled<R>(c,0),Scaled<R>(s,0)};
}
struct Input {
    const double *r,*i,*re,*ie;
    long long n; int limbs;
};
struct Output {
    double *r,*i,*re,*ie;
    long long n; int limbs;
};
template<class R> GAUSSIAN_SCALED_HD Scaled<R> load_real(const Input& p,long long index,bool imag=false) {
    Scaled<R> v;
    const double *c=imag?p.i:p.r,*e=imag?p.ie:p.re;
    for(int j=0;j<p.limbs;++j) {
        long long k=index+p.n*j;
        v=v+Scaled<R>(R(c[k]),static_cast<long long>(e[k]));
    }
    return v;
}
template<class R> GAUSSIAN_SCALED_HD Complex<R> load_complex(const Input& p,long long index) {
    return {load_real<R>(p,index),load_real<R>(p,index,true)};
}
template<class R> GAUSSIAN_SCALED_HD void store_real(const Scaled<R>& a,Output& o,long long index,bool imag=false) {
    double *c=imag?o.i:o.r,*e=imag?o.ie:o.re;
    bool raw=a.e>=-2147483647LL && a.e<=2147483647LL;
    for(int j=0;j<o.limbs;++j) {
        double v=Ops<R>::limb(a.m,j);
        double d=ldexp(v,static_cast<int>(a.e));
        if(!isfinite(d)||ldexp(d,-static_cast<int>(a.e))!=v)raw=false;
    }
    for(int j=0;j<o.limbs;++j) {
        long long k=index+o.n*j;
        c[k]=raw?ldexp(Ops<R>::limb(a.m,j),static_cast<int>(a.e)):Ops<R>::limb(a.m,j);
        e[k]=raw?0:double(a.e);
    }
}
template<class R> GAUSSIAN_SCALED_HD void store(const Complex<R>& v,Output& o,long long index) {
    store_real(v.r,o,index);store_real(v.i,o,index,true);
}
}
