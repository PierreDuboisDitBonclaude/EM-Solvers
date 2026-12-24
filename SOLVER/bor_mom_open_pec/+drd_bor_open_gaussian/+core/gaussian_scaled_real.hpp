#pragma once
#include "gaussian_scaled_arithmetic.hpp"
#include <stdexcept>

namespace drd_gaussian_scaled {
template<class Q> inline Q logarithm_two() { return Q::_log2; }
template<> inline double logarithm_two<double>() { return std::log(2.0); }

template<class Q> struct Real {
  Scaled<Q> v;
  Real(double a=0) : v(a) {}
  Real(Scaled<Q> a) : v(a) {}
  Real(const Q& a,long long exponent) : v(a,exponent) {}
  double value() const {
    if(v.e>2147483647LL) return std::copysign(INFINITY,Ops<Q>::value(v.m));
    if(v.e< -2147483647LL) return std::copysign(0.0,Ops<Q>::value(v.m));
    return std::ldexp(Ops<Q>::value(v.m),static_cast<int>(v.e));
  }
  Real& operator+=(Real b) { v=v+b.v; return *this; }
  friend Real operator+(Real a,Real b) { return a.v+b.v; }
  friend Real operator-(Real a,Real b) { return a.v-b.v; }
  friend Real operator-(Real a) { return -a.v; }
  friend Real operator*(Real a,Real b) { return a.v*b.v; }
  friend Real operator/(Real a,Real b) { return a.v/b.v; }
  friend bool operator==(Real a,Real b) { return (a.v-b.v).zero(); }
  friend bool operator!=(Real a,Real b) { return !(a==b); }
  friend bool operator<(Real a,Real b) { return Ops<Q>::value((a.v-b.v).m)<0; }
  friend bool operator>=(Real a,Real b) { return !(a<b); }
  friend Real sqrt(Real a) { return root(a.v); }
  friend Real sin(Real a) { return cis(a.v).i; }
  friend Real cos(Real a) { return cis(a.v).r; }
  friend Real atan2(Real y,Real x) {
    if(y.v.zero() && x.v.zero()) return Real(0);
    const long long e=y.v.zero()?x.v.e:(x.v.zero()?y.v.e:(x.v.e>y.v.e?x.v.e:y.v.e));
    const double ym=y.v.zero() || y.v.e-e < -1074 ? 0 : std::ldexp(Ops<Q>::value(y.v.m),static_cast<int>(y.v.e-e));
    const double xm=x.v.zero() || x.v.e-e < -1074 ? 0 : std::ldexp(Ops<Q>::value(x.v.m),static_cast<int>(x.v.e-e));
    Real angle(std::atan2(ym,xm));
    for(int iteration=0;iteration<Ops<Q>::count()+2;++iteration) {
      const auto sc=cis(angle.v);
      const Real s(sc.i),c(sc.r);
      angle=angle+(y*c-x*s)/(x*c+y*s);
    }
    return angle;
  }
  friend Real exp(Real a) {
    // Split the exponential before evaluation, preserving an unbounded result scale.
    const double approx=a.value()/std::log(2.0);
    if(!std::isfinite(approx) || std::fabs(approx)>1073741824.0)
      throw std::runtime_error("Exponential exponent exceeds the canonical transport range.");
    const long long e=static_cast<long long>(std::floor(approx));
    if(a.v.e < -1074) return Real(1)+a;
    const Q raw=Ops<Q>::shift(a.v.m,static_cast<int>(a.v.e));
    using std::exp;
    return Real(exp(raw-Q(static_cast<double>(e))*logarithm_two<Q>()),e);
  }
  friend Real log(Real a) {
    using std::log;
    return Real(log(a.v.m),0)+Real(logarithm_two<Q>()*Q(static_cast<double>(a.v.e)),0);
  }
};

template<class Q,int Limbs> struct Traits {
  using Real=drd_gaussian_scaled::Real<Q>;
  static Real pi() { return Real(Ops<Q>::pi2()*Q(2),0); }
  static Real load(const double *p,const double *ex,std::size_t i,
                   std::size_t stride,int limbs,double fallback,std::size_t exponent_stride=0) {
    if(!p) return Real(fallback);
    Real value;
    for(int l=limbs-1;l>=0;--l)
      value += Real(Q(p[i+stride*l]),ex?static_cast<long long>(ex[i+exponent_stride*l]):0);
    return value;
  }
  static void store(Real value,double *p,double *ex,std::size_t i,
                    std::size_t stride,int) {
    Output out{p,nullptr,ex,nullptr,static_cast<long long>(stride),Limbs};
    store_real(value.v,out,i,false);
  }
};
}
