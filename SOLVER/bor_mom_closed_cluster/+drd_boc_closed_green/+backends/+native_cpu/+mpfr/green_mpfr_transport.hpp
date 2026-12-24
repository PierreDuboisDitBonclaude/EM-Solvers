#pragma once
#include "mpfr_real.hpp"
#include "../../../+core/green_precision_transport.hpp"
namespace drd_green_mpfr {
struct Traits {
  using Real=drd_mpfr::Real;
  static Real pi() { return drd_mpfr::pi(); }
  static Real load(const double *p,const double *ex,std::size_t i,
                   std::size_t stride,int limbs,double fallback,std::size_t exponent_stride=0) {
    return drd_mpfr::load_components(p,ex,i,stride,limbs,fallback,exponent_stride);
  }
  static void store(Real r,double *p,double *ex,std::size_t i,
                    std::size_t stride,int limbs) {
    drd_mpfr::store_components(r,p,ex,i,stride,limbs);
  }
};
}
