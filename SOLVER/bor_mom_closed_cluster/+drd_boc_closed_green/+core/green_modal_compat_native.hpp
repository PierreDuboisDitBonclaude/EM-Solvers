#pragma once
#include "green_modal_native_core.hpp"
#include "../+backends/+native_cpu/+fp64_compat/+shared_native_cpu/drd_native_cpu_core.hpp"

namespace drd_green_modal {
// A raw binary64 type, deliberately separate from the scaled one-limb type.
struct CompatReal {
  double v;
  CompatReal(double x=0) : v(x) {}
  double value() const { return v; }
  CompatReal& operator+=(CompatReal b) { v+=b.v; return *this; }
  friend CompatReal operator+(CompatReal a,CompatReal b) { return a.v+b.v; }
  friend CompatReal operator-(CompatReal a,CompatReal b) { return a.v-b.v; }
  friend CompatReal operator-(CompatReal a) { return -a.v; }
  friend CompatReal operator*(CompatReal a,CompatReal b) { return a.v*b.v; }
  friend CompatReal operator/(CompatReal a,CompatReal b) { return a.v/b.v; }
  friend bool operator==(CompatReal a,CompatReal b) { return a.v==b.v; }
  friend bool operator!=(CompatReal a,CompatReal b) { return a.v!=b.v; }
  friend bool operator<(CompatReal a,CompatReal b) { return a.v<b.v; }
  friend bool operator>=(CompatReal a,CompatReal b) { return a.v>=b.v; }
  friend CompatReal sqrt(CompatReal a) { return std::sqrt(a.v); }
  friend CompatReal sin(CompatReal a) { return std::sin(a.v); }
  friend CompatReal cos(CompatReal a) { return std::cos(a.v); }
  friend CompatReal atan2(CompatReal y,CompatReal x) { return std::atan2(y.v,x.v); }
};
struct CompatTraits {
  using Real=CompatReal;
  static Real pi() { return drd_native_cpu::kPi; }
  static Real load(const double*,const double*,std::size_t,std::size_t,int,
                   double fallback,std::size_t=0) { return fallback; }
  static void store(Real a,double* p,double* ex,std::size_t i,std::size_t,int) {
    p[i]=a.v; if(ex) ex[i]=0;
  }
};

template<> inline bool Core<CompatTraits>::direct_green(
    const Kernel& source,const std::vector<C>& current,const std::vector<Real>& target,
    std::size_t nt,const Real& frequency,const Real& wave_number,const Real& permeability,
    bool ce,std::vector<C>& electric,std::vector<C>& magnetic) {
  const std::size_t ns=source.point_count;
  std::vector<double> xyz(ns*3),weight(ns);
  std::vector<drd_native_cpu::Complex> j(ns*3);
  for(std::size_t i=0;i<ns*3;++i) {
    xyz[i]=source.global[i].v; j[i]={current[i].r.v,current[i].i.v};
  }
  for(std::size_t i=0;i<ns;++i) weight[i]=source.weight[i].v;
  electric.assign(nt*3,zero_complex()); magnetic.assign(nt*3,zero_complex());
  std::atomic<bool> coincident(false);
#pragma omp parallel for schedule(static) if(nt>1)
  for(std::ptrdiff_t p=0;p<static_cast<std::ptrdiff_t>(nt);++p) {
    drd_green_runtime::observe_loop();
    const double observation[3]={target[p].v,target[p+nt].v,target[p+2*nt].v};
    drd_native_cpu::Complex e[3],h[3];
    try {
      // Retain the historical CPU pair equations and source accumulation order.
      drd_native_cpu::green_fields(observation,1,xyz.data(),ns,j.data(),weight.data(),
          wave_number.v,frequency.v,permeability.v,ce,1,e,h);
      for(int c=0;c<3;++c) {
        electric[p+nt*c]={e[c].real(),e[c].imag()};
        magnetic[p+nt*c]={h[c].real(),h[c].imag()};
      }
    } catch(const std::invalid_argument&) { coincident.store(true,std::memory_order_relaxed); }
  }
  return !coincident.load(std::memory_order_relaxed);
}
}
