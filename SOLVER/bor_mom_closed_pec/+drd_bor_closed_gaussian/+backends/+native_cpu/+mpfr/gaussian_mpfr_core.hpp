#pragma once
#include "../../../+core/gaussian_analytic_native_core.hpp"
#include "mpfr_real.hpp"

namespace drd_gaussian_analytic {
template <> inline double value(drd_mpfr::Real value) { return value.value(); }
template <> inline drd_mpfr::Real pi_value<drd_mpfr::Real>() {
  return drd_mpfr::pi();
}
} // namespace drd_gaussian_analytic
