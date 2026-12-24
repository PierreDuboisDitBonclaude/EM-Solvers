#pragma once
#include "mpfr_real.hpp"
#include "../../../+core/swe_from_currents_scaled_native_core.hpp"

namespace drd_swe_project_qd {
template <> struct Ops<drd_mpfr::Real> {
  static drd_mpfr::Real pi() { return drd_mpfr::pi(); }
  static double value(const drd_mpfr::Real &a) { return a.value(); }
  static void worker_cleanup() { drd_mpfr::api->free_cache(MPFR_FREE_LOCAL_CACHE); }
  static long long exponent2(const drd_mpfr::Real &a) { long e=0; a.normalized_double(e); return e; }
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
} // namespace drd_swe_project_qd

namespace drd_swe_project_mpfr {
inline void solve(const drd_mpfr::Api &api, mpfr_prec_t bits, int order_count,
                  const double *xyz, const double *current_real,
                  const double *current_imag, const double *weights,
                  const double *ring_id, const double *center,
                  std::size_t point_count, const double *m_values,
                  int mode_count, double wave_number, double impedance,
                  double *q1_real, double *q1_imag, double *q2_real,
                  double *q2_imag, double *q1_real_limbs = nullptr,
                  std::int64_t *q1_real_exponents = nullptr,
                  double *q1_imag_limbs = nullptr,
                  std::int64_t *q1_imag_exponents = nullptr,
                  double *q2_real_limbs = nullptr,
                  std::int64_t *q2_real_exponents = nullptr,
                  double *q2_imag_limbs = nullptr,
                  std::int64_t *q2_imag_exponents = nullptr) {
  drd_mpfr::context(api, bits);
  drd_swe_project_qd::solve<drd_mpfr::Real>(
      order_count, xyz, current_real, current_imag, weights, ring_id, center,
      point_count, m_values, mode_count, wave_number, impedance, q1_real,
      q1_imag, q2_real, q2_imag, q1_real_limbs, q1_real_exponents,
      q1_imag_limbs, q1_imag_exponents, q2_real_limbs, q2_real_exponents,
      q2_imag_limbs, q2_imag_exponents, api.thread_safe());
}
} // namespace drd_swe_project_mpfr
