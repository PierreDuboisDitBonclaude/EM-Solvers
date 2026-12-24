#pragma once
#include "mpfr_real.hpp"
#include "../../../+core/local_spherical_scaled_native_core.hpp"

namespace drd_local_spherical_scaled {
template <> struct Ops<drd_local_mpfr::Real> {
  static drd_local_mpfr::Real pi() { return drd_local_mpfr::pi(); }
  static double value(const drd_local_mpfr::Real &a) { return a.value(); }
  static void worker_cleanup() { drd_local_mpfr::api->free_cache(MPFR_FREE_LOCAL_CACHE); }
  static long long exponent2(const drd_local_mpfr::Real &a) { long e=0; a.normalized_double(e); return e; }
  static int bits() {
    return static_cast<int>(drd_local_mpfr::precision_bits);
  }
  static drd_local_mpfr::Real scale2(const drd_local_mpfr::Real &a,
                                     long long exponent) {
    return a.scaled(static_cast<long>(exponent));
  }
};

template <> struct LimbAccess<drd_local_mpfr::Real> {
  static int count() {
    return static_cast<int>((drd_local_mpfr::precision_bits + 52) / 53) + 1;
  }
  static void store(const drd_local_mpfr::Real &value,
                    long long outer_exponent, std::size_t output_index,
                    std::size_t value_count, double *limbs,
                    std::int64_t *exponents) {
    drd_local_mpfr::Real residual(value);
    for (int limb = 0; limb < count(); ++limb) {
      const std::size_t index =
          output_index + value_count * static_cast<std::size_t>(limb);
      if (residual == drd_local_mpfr::Real(0)) {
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
                 drd_local_mpfr::Real(component).scaled(component_exponent);
    }
  }
};
} // namespace drd_local_spherical_scaled

namespace drd_local_spherical_mpfr {
inline void solve(
    const drd_local_mpfr::Api &api, mpfr_prec_t precision_bits,
    int order_count, const double *source_xyz, const double *current_real,
    const double *current_imag, const double *weights, const double *ring_id,
    std::size_t source_count, const double *target_xyz,
    std::size_t target_count, const double *center, const double *input_m,
    int mode_count, bool second_kind, double q1_factor_real,
    double q1_factor_imag, double q2_factor_real, double q2_factor_imag,
    double wave_number, double impedance, double *e_real, double *e_imag,
    double *h_real, double *h_imag, double *q1_real, double *q1_imag,
    double *q2_real, double *q2_imag, double *q1_real_limbs = nullptr,
    std::int64_t *q1_real_exponents = nullptr,
    double *q1_imag_limbs = nullptr,
    std::int64_t *q1_imag_exponents = nullptr,
    double *q2_real_limbs = nullptr,
    std::int64_t *q2_real_exponents = nullptr,
    double *q2_imag_limbs = nullptr,
    std::int64_t *q2_imag_exponents = nullptr, int requested_threads = 0) {
  int effective_threads=requested_threads;
#ifdef _OPENMP
  if (effective_threads==0) effective_threads=omp_get_max_threads();
#endif
  if (!api.thread_safe() && effective_threads>1)
    throw std::runtime_error("Parallel MPFR requires a thread-safe runtime.");
  drd_local_mpfr::context(api, precision_bits);
  using R = drd_local_mpfr::Real;
  drd_local_spherical_scaled::solve<R>(
      order_count, source_xyz, current_real, current_imag, weights, ring_id,
      source_count, target_xyz, target_count, center, input_m, mode_count,
      second_kind, {R(q1_factor_real), R(q1_factor_imag)},
      {R(q2_factor_real), R(q2_factor_imag)}, wave_number, impedance, e_real,
      e_imag, h_real, h_imag, q1_real, q1_imag, q2_real, q2_imag,
      q1_real_limbs, q1_real_exponents, q1_imag_limbs, q1_imag_exponents,
      q2_real_limbs, q2_real_exponents, q2_imag_limbs, q2_imag_exponents,
      api.thread_safe(), requested_threads);
}
} // namespace drd_local_spherical_mpfr
