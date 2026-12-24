#pragma once
#include <cmath>
#include <cstdint>
#ifndef PTD_DEVICE
#define PTD_DEVICE
#endif
namespace ptd {
template<class M> struct Base;

// Independent real/imaginary exponents are supplied by the complex core.
// Mantissa operations reuse FP64, QD, or the existing CUDA expansions.
template<class M> struct Scaled {
    M m;
    long long e;
    PTD_DEVICE Scaled(double d=0):m(Base<M>::from(d)),e(0){ normalize(); }
    PTD_DEVICE Scaled(M v,long long exponent):m(v),e(exponent){ normalize(); }
    PTD_DEVICE void normalize() {
        double d=Base<M>::value(m);
        if(d==0){e=0;return;}
        int shift=0;frexp(d,&shift);
        m=Base<M>::shift(m,-shift);e+=shift;
    }
    PTD_DEVICE friend Scaled operator-(Scaled a){a.m=Base<M>::neg(a.m);return a;}
    PTD_DEVICE friend Scaled operator+(Scaled a,Scaled b){
        if(Base<M>::value(a.m)==0)return b;
        if(Base<M>::value(b.m)==0)return a;
        if(a.e<b.e){Scaled tmp=a;a=b;b=tmp;}
        long long difference=a.e-b.e;
        if(difference>1100)return a;
        return Scaled(Base<M>::add(a.m,Base<M>::shift(b.m,-int(difference))),a.e);
    }
    PTD_DEVICE friend Scaled operator-(Scaled a,Scaled b){return a+(-b);}
    PTD_DEVICE friend Scaled operator*(Scaled a,Scaled b){
        return Scaled(Base<M>::mul(a.m,b.m),a.e+b.e);
    }
    PTD_DEVICE friend Scaled operator/(Scaled a,Scaled b){
        return Scaled(Base<M>::div(a.m,b.m),a.e-b.e);
    }
    PTD_DEVICE friend bool operator<(Scaled a,Scaled b){return Base<M>::value((a-b).m)<0;}
    PTD_DEVICE friend bool operator>(Scaled a,Scaled b){return b<a;}
    PTD_DEVICE friend bool operator>=(Scaled a,Scaled b){return !(a<b);}
    PTD_DEVICE friend bool operator==(Scaled a,Scaled b){return Base<M>::value((a-b).m)==0;}
    PTD_DEVICE friend bool operator!=(Scaled a,Scaled b){return !(a==b);}
    PTD_DEVICE friend Scaled sqrt(Scaled a){
        if(a.e%2){a.m=Base<M>::shift(a.m,1);--a.e;}
        return Scaled(Base<M>::sqrt(a.m),a.e/2);
    }
    PTD_DEVICE friend Scaled sin(Scaled a){
        if(a.e < -300)return a;
        return Scaled(Base<M>::sin(Base<M>::shift(a.m,int(a.e))),0);
    }
    PTD_DEVICE friend Scaled cos(Scaled a){
        if(a.e < -300)return Scaled(1);
        return Scaled(Base<M>::cos(Base<M>::shift(a.m,int(a.e))),0);
    }
};

template<class R> struct Transport;
template<class M> struct Transport<Scaled<M>> {
    using R=Scaled<M>;
    PTD_DEVICE static R pi(){return R(Base<M>::pi(),0);}
    PTD_DEVICE static R load(const double* a,long long rows,long long row,int limbs,bool imaginary){
        R v(0);
        int start=imaginary?limbs:0;
        for(int j=limbs-1;j>=0;--j){
            long long exponent=(long long)a[row+rows*(2*limbs+start+j)];
            R term(a[row+rows*(start+j)]);term.e+=exponent;v=v+term;
        }
        return v;
    }
    PTD_DEVICE static void store(R a,double* out,long long rows,long long row,int limbs,bool imaginary){
        int start=imaginary?limbs:0;
        for(int j=0;j<limbs;++j){
            out[row+rows*(start+j)]=Base<M>::limb(a.m,j);
            out[row+rows*(2*limbs+start+j)]=double(a.e);
        }
    }
    PTD_DEVICE static bool phase_ok(R a){return a<R(35184372088832.0)&&a>R(-35184372088832.0);}
};
} // namespace ptd
