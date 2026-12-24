#pragma once
#include "gaussian_scaled_arithmetic.hpp"
namespace drd_gaussian_device {
template<int L> struct Real {
  using Q=drd_gaussian_scaled::Expansion<L>;
  using S=drd_gaussian_scaled::Scaled<Q>;
  S v;
  __device__ Real(double a=0):v(a){}
  __device__ Real(S a):v(a){}
  __device__ double value()const { return ldexp(v.m.x[0],static_cast<int>(v.e)); }
  __device__ Real& operator+=(Real b) { v=v+b.v; return *this; }
  __device__ friend Real operator+(Real a,Real b){return a.v+b.v;}
  __device__ friend Real operator-(Real a,Real b){return a.v-b.v;}
  __device__ friend Real operator-(Real a){return -a.v;}
  __device__ friend Real operator*(Real a,Real b){return a.v*b.v;}
  __device__ friend Real operator/(Real a,Real b){return a.v/b.v;}
  __device__ friend bool operator==(Real a,Real b){return (a.v-b.v).zero();}
  __device__ friend bool operator!=(Real a,Real b){return !(a==b);}
  __device__ friend bool operator<(Real a,Real b){return (a.v-b.v).m.x[0]<0;}
  __device__ friend Real sqrt(Real a){return drd_gaussian_scaled::root(a.v);}
  __device__ friend Real sin(Real a){return drd_gaussian_scaled::cis(a.v).i;}
  __device__ friend Real cos(Real a){return drd_gaussian_scaled::cis(a.v).r;}
  __device__ static Real pi() {
    return S(drd_gaussian_scaled::Ops<Q>::pi2()*Q(2),0);
  }
  __device__ static Real ln2() {
    const double parts[4]={6.931471805599452862e-1,2.319046813846299558e-17,
      5.707708438416212066e-34,-3.582432210601811423e-50};
    Q q; for(int l=0;l<L;++l)q.x[l]=parts[l]; return S(q,0);
  }
  __device__ friend Real exp(Real a) {
    const double approx=floor(a.value()/0.6931471805599453094);
    if(!isfinite(approx)||fabs(approx)>1073741824.0) return Real(NAN);
    const long long exponent=static_cast<long long>(approx);
    const Real t=a-Real(static_cast<double>(exponent))*ln2();
    Real term(1),out(1);
    for(int j=1;j<=24+14*L;++j) { term=term*t/Real(j); out+=term; }
    out.v.e+=exponent; return out;
  }
  __device__ friend Real log(Real a) {
    const long long exponent=a.v.e; a.v.e=0;
    const Real z=(a-Real(1))/(a+Real(1)),z2=z*z;
    Real term=z,out=z;
    for(int j=1;j<=30+25*L;++j) { term=term*z2; out+=term/Real(2*j+1); }
    return Real(2)*out+Real(static_cast<double>(exponent))*ln2();
  }
};
}
