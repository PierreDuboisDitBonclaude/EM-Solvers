#pragma once
#include "mpfr_real.hpp"
#include "../../../+core/imported_swe_scaled_native_core.hpp"

namespace drd_imported_swe_scaled {
template <> struct Ops<drd_mpfr::Real> {
  static drd_mpfr::Real pi() { return drd_mpfr::pi(); }
  static double value(const drd_mpfr::Real &a) { return a.value(); }
  static long long exponent(const drd_mpfr::Real &a) {
    long e=0; a.normalized_double(e); return e;
  }
  static bool finite(const drd_mpfr::Real &a) {
    long e=0; return std::isfinite(a.normalized_double(e));
  }
  static bool coordinate_exponent(long long e) {
    return e>=std::numeric_limits<long>::min() && e<=std::numeric_limits<long>::max();
  }
  static int bits() { return static_cast<int>(drd_mpfr::precision_bits); }
  static drd_mpfr::Real scale2(const drd_mpfr::Real &a,
                               long long exponent) {
    return a.scaled(static_cast<long>(exponent));
  }
};

template <> struct LimbAccess<drd_mpfr::Real> {
  static int count() {
    return static_cast<int>((drd_mpfr::precision_bits + 52) / 53) + 1;
  }
  static void store(const drd_mpfr::Real &value, long long outer_exponent,
                    std::size_t output_index, std::size_t value_count,
                    double *limbs, std::int64_t *exponents) {
    drd_mpfr::Real residual(value);
    for (int limb = 0; limb < count(); ++limb) {
      const std::size_t index =
          output_index + value_count * static_cast<std::size_t>(limb);
      if (residual == drd_mpfr::Real(0)) {
        limbs[index] = 0.0;
        exponents[index] = 0;
        continue;
      }
      long component_exponent = 0;
      const double component = residual.normalized_double(component_exponent);
      limbs[index] = component;
      exponents[index] = static_cast<std::int64_t>(
          outer_exponent + static_cast<long long>(component_exponent));
      residual = residual -
                 drd_mpfr::Real(component).scaled(component_exponent);
    }
  }
};
} // namespace drd_imported_swe_scaled

namespace drd_imported_swe_mpfr {
inline void solve(const drd_mpfr::Api &api, mpfr_prec_t bits, int order_count,
                  const double *theta, const double *theta_weights,
                  int theta_count, const double *phi, int phi_count,
                  const double *er_real, const double *er_imag,
                  const double *et_real, const double *et_imag,
                  const double *ep_real, const double *ep_imag, bool farfield,
                  double radius, double wave_number, double admittance,
                  int maximum_m, double *q_real, double *q_imag,
                  double *q_real_limbs = nullptr,
                  std::int64_t *q_real_exponents = nullptr,
                  double *q_imag_limbs = nullptr,
                  std::int64_t *q_imag_exponents = nullptr, int input_components = 0,
                  const double *boundary = nullptr, int *observed_threads = nullptr,
                  double *physical_limbs = nullptr, std::int64_t *physical_exponents = nullptr) {
  drd_mpfr::context(api, bits);
  drd_imported_swe_scaled::solve<drd_mpfr::Real>(
      order_count, theta, theta_weights, theta_count, phi, phi_count, er_real,
      er_imag, et_real, et_imag, ep_real, ep_imag, farfield, radius,
      wave_number, admittance, maximum_m, q_real, q_imag, q_real_limbs,
      q_real_exponents, q_imag_limbs, q_imag_exponents, api.thread_safe(), input_components, boundary, observed_threads,physical_limbs,physical_exponents);
}
} // namespace drd_imported_swe_mpfr
