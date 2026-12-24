#pragma once
#include <qd/dd_real.h>
#include <qd/qd_real.h>
#include "../ptd_scaled_arithmetic.hpp"
#include "mpfr/mpfr_real.hpp"
namespace ptd {
template<> struct Base<double>{
    static double from(double x){return x;}
    static double value(double x){return x;}
    static double shift(double x,int n){return std::ldexp(x,n);}
    static double neg(double x){return -x;}
    static double add(double a,double b){return a+b;}
    static double mul(double a,double b){return a*b;}
    static double div(double a,double b){return a/b;}
    static double sqrt(double a){return std::sqrt(a);}
    static double sin(double a){return std::sin(a);}
    static double cos(double a){return std::cos(a);}
    static double pi(){return 3.14159265358979323846;}
    static double limb(double a,int j){return j==0?a:0;}
};
template<class M> struct QDBase {
    static M from(double x){return M(x);}
    static double value(M x){return to_double(x);}
    static M shift(M x,int n){return ldexp(x,n);}
    static M neg(M x){return -x;}
    static M add(M a,M b){return a+b;}
    static M mul(M a,M b){return a*b;}
    static M div(M a,M b){return a/b;}
    static M sqrt(M a){return ::sqrt(a);}
    static M sin(M a){return ::sin(a);}
    static M cos(M a){return ::cos(a);}
    static M pi(){return M::_pi;}
};
template<> struct Base<dd_real>:QDBase<dd_real>{
    static double limb(dd_real a,int j){return j==0?a._hi():(j==1?a._lo():0);}
};
template<> struct Base<qd_real>:QDBase<qd_real>{
    static double limb(qd_real a,int j){return j<4?a[j]:0;}
};
template<> struct Transport<drd_mpfr::R>{
    using R=drd_mpfr::R;
    static R pi(){return drd_mpfr::pi();}
    static R shift(R v,long e){R r;drd_mpfr::a->shift(r.data(),v.data(),e,MPFR_RNDN);return r;}
    static R load(const double*a,long long rows,long long row,int limbs,bool imaginary){
        R v(0);int start=imaginary?limbs:0;
        for(int j=limbs-1;j>=0;--j)
            v=v+shift(R(a[row+rows*(start+j)]),(long)a[row+rows*(2*limbs+start+j)]);
        return v;
    }
    static void store(R v,double*out,long long rows,long long row,int limbs,bool imaginary){
        R residual(v);int start=imaginary?limbs:0;
        for(int j=0;j<limbs;++j){
            mpfr_exp_t e=0;double d=0;
            if(residual!=R(0))d=drd_mpfr::a->getexp(&e,residual.data(),MPFR_RNDN);
            out[row+rows*(start+j)]=d;
            out[row+rows*(2*limbs+start+j)]=double(e);
            residual=residual-shift(R(d),(long)e);
        }
    }
    static bool phase_ok(const R&){return true;}
};
} // namespace ptd
