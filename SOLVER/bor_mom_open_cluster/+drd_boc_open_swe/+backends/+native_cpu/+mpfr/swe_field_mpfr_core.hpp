#pragma once
#include "../../../+core/swe_field_scaled_native_core.hpp"
#include "mpfr_real.hpp"

namespace drd_swe_field_qd {
template <> struct Ops<drd_mpfr::Real> {
  static drd_mpfr::Real pi() { return drd_mpfr::pi(); }
  static double value(const drd_mpfr::Real &a) { return a.value(); }
  static int bits() { return static_cast<int>(drd_mpfr::precision_bits); }
  static drd_mpfr::Real scale2(const drd_mpfr::Real &a, long long exponent) {
    return a.scaled(static_cast<long>(exponent));
  }
};

template <> struct LimbInput<drd_mpfr::Real> {
  static int count() {
    return static_cast<int>((drd_mpfr::precision_bits + 52) / 53) + 1;
  }
};
template <> inline drd_mpfr::Real real_argument(const Scaled<drd_mpfr::Real> &value) {
  return value.mantissa.scaled(static_cast<long>(value.exponent));
}
template <> inline void Scaled<drd_mpfr::Real>::normalize() {
  if (mantissa == drd_mpfr::Real(0)) { exponent = 0; return; }
  long long shift = 0;
  mantissa.normalized_double(shift);
  mantissa = mantissa.scaled(static_cast<long>(-shift));
  exponent += shift;
}

template <> inline void store_scaled_value(const Scaled<drd_mpfr::Real> &value,
    std::size_t index, std::size_t count, double *components, std::int64_t *exponents) {
  if (!components || !exponents) return;
  drd_mpfr::Real residual = value.mantissa;
  for (int limb=0;limb<LimbInput<drd_mpfr::Real>::count();++limb) {
    long long shift = 0;
    const double part = residual == drd_mpfr::Real(0) ? 0.0 : residual.normalized_double(shift);
    const std::size_t slot = index+count*limb;
    components[slot] = part;
    exponents[slot] = part == 0.0 ? 0 : value.exponent+shift;
    residual = residual-drd_mpfr::Real(part).scaled(static_cast<long>(shift));
  }
}
} // namespace drd_swe_field_qd

namespace drd_swe_field_mpfr {
inline void solve(const drd_mpfr::Api &api, mpfr_prec_t bits, int order_count,
                  const double *q_real, const double *q_imag,
                  const double *q_real_limbs,
                  const std::int64_t *q_real_exponents,
                  const double *q_imag_limbs,
                  const std::int64_t *q_imag_exponents,
                  const double *radius, const double *theta, const double *phi,
                  std::size_t point_count, double wave_number, double eta_admit,
                  const double *alpha, bool farfield, double *e_real,
                  double *e_imag, double *h_real, double *h_imag,
                  double *e_real_components = nullptr,
                  std::int64_t *e_real_exponents = nullptr,
                  double *e_imag_components = nullptr,
                  std::int64_t *e_imag_exponents = nullptr,
                  double *h_real_components = nullptr,
                  std::int64_t *h_real_exponents = nullptr,
                  double *h_imag_components = nullptr,
                  std::int64_t *h_imag_exponents = nullptr, int packed_geometry = false,
                  int *threads_used = nullptr) {
  drd_mpfr::context(api, bits);
  drd_swe_field_qd::solve<drd_mpfr::Real>(
      order_count, q_real, q_imag, q_real_limbs, q_real_exponents,
      q_imag_limbs, q_imag_exponents, radius, theta, phi, point_count,
      wave_number, eta_admit, alpha, farfield, e_real, e_imag, h_real, h_imag,
      api.thread_safe(), e_real_components, e_real_exponents,
      e_imag_components, e_imag_exponents, h_real_components,
      h_real_exponents, h_imag_components, h_imag_exponents, packed_geometry, threads_used);
}
} // namespace drd_swe_field_mpfr
