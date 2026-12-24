#pragma once

#include "../../../+core/gaussian_analytic_native_core.hpp"

namespace drd_gaussian_analytic {
template <> inline double value(double a) { return a; }
template <> inline double pi_value<double>() {
  return 3.141592653589793238462643383279502884;
}
} // namespace drd_gaussian_analytic

namespace drd_gaussian_fp64_compat = drd_gaussian_analytic;
