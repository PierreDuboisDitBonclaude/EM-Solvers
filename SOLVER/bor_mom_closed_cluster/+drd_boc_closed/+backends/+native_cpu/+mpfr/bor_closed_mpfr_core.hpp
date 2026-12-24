#pragma once
#include "mpfr_real.hpp"
#include "../+double_double/bor_closed_precision_lu.hpp"
namespace drd_bor_closed_lu {
template<>struct Ops<drd_bor_closed_mpfr::Real>{
 static void cleanup(){drd_bor_closed_mpfr::api->free_cache();}
 static double value(const drd_bor_closed_mpfr::Real&v){return v.output();}
 static int limbs(){return 0;}
 static void store(const drd_bor_closed_mpfr::Real&,double*,std::size_t,std::size_t){}
};
}
namespace drd_bor_closed_mpfr {
inline int solve(const Api&api,mpfr_prec_t precision,const double*ar,const double*ai,
 const double*br,const double*bi,std::size_t n,std::size_t modes,double*xr,double*xi,
 double*residual){context(api,precision);return drd_bor_closed_lu::solve<Real>(ar,ai,br,bi,n,modes,xr,xi,nullptr,nullptr,residual,api.thread_safe());}
}
