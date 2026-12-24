#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace drd_field_combine_fp64 {

struct Complex {
  double real;
  double imag;
};

inline Complex add(Complex first, Complex second) {
  return {first.real + second.real, first.imag + second.imag};
}

inline Complex multiply(Complex first, Complex second) {
  return {first.real * second.real - first.imag * second.imag,
          first.real * second.imag + first.imag * second.real};
}

struct ScaledComplex {
  double real;
  double imag;
  long long exponent;

  ScaledComplex() : real(0.0), imag(0.0), exponent(0) {}
  ScaledComplex(double real_value, double imag_value,
                long long exponent_value = 0)
      : real(real_value), imag(imag_value), exponent(exponent_value) {
    normalize();
  }

  bool zero() const { return real == 0.0 && imag == 0.0; }

  void normalize() {
    const double magnitude = std::hypot(real, imag);
    if (magnitude == 0.0) {
      exponent = 0;
      return;
    }
    int shift = 0;
    std::frexp(magnitude, &shift);
    real = std::ldexp(real, -shift);
    imag = std::ldexp(imag, -shift);
    exponent += shift;
  }
};

inline ScaledComplex add(ScaledComplex first, ScaledComplex second) {
  if (first.zero())
    return second;
  if (second.zero())
    return first;
  if (first.exponent < second.exponent)
    std::swap(first, second);
  const long long difference = first.exponent - second.exponent;
  if (difference > 1074)
    return first;
  const double alignment = std::ldexp(1.0, -static_cast<int>(difference));
  return ScaledComplex(first.real + second.real * alignment,
                       first.imag + second.imag * alignment,
                       first.exponent);
}

inline ScaledComplex multiply(const ScaledComplex &first,
                              const ScaledComplex &second) {
  if (first.zero() || second.zero())
    return ScaledComplex();
  return ScaledComplex(first.real * second.real - first.imag * second.imag,
                       first.real * second.imag + first.imag * second.real,
                       first.exponent + second.exponent);
}

inline double output_component(double mantissa, long long exponent) {
  if (mantissa == 0.0)
    return 0.0;
  if (exponent > std::numeric_limits<int>::max())
    return std::copysign(std::numeric_limits<double>::infinity(), mantissa);
  if (exponent < std::numeric_limits<int>::min())
    return std::copysign(0.0, mantissa);
  return std::ldexp(mantissa, static_cast<int>(exponent));
}

inline void combine_compat(
    const double *values_real, const double *values_imag,
    const double *coefficients_real, const double *coefficients_imag,
    std::size_t output_count, std::size_t field_count, bool parallel,
    double *result_real, double *result_imag, int *threads_used = nullptr) {
  if (threads_used != nullptr)
    *threads_used = 1;
#pragma omp parallel for schedule(static) if (parallel && output_count > 1)
  for (std::ptrdiff_t output_index = 0;
       output_index < static_cast<std::ptrdiff_t>(output_count);
       ++output_index) {
#ifdef _OPENMP
    if (output_index == 0 && threads_used != nullptr)
      *threads_used = omp_get_num_threads();
#endif
    Complex total{0.0, 0.0};
    for (std::size_t field_index = 0; field_index < field_count;
         ++field_index) {
      const std::size_t value_index =
          static_cast<std::size_t>(output_index) + output_count * field_index;
      const Complex value{values_real[value_index],
                          values_imag == nullptr ? 0.0
                                                 : values_imag[value_index]};
      const Complex coefficient{
          coefficients_real[field_index],
          coefficients_imag == nullptr ? 0.0
                                       : coefficients_imag[field_index]};
      total = add(total, multiply(value, coefficient));
    }
    result_real[output_index] = total.real;
    result_imag[output_index] = total.imag;
  }
}

inline void combine_scaled(
    const double *values_real, const double *values_imag,
    const double *coefficients_real, const double *coefficients_imag,
    std::size_t output_count, std::size_t field_count, bool parallel,
    double *result_real, double *result_imag, double *mantissa_real,
    double *mantissa_imag, std::int64_t *exponent) {
#pragma omp parallel for schedule(static) if (parallel && output_count > 1)
  for (std::ptrdiff_t output_index = 0;
       output_index < static_cast<std::ptrdiff_t>(output_count);
       ++output_index) {
    ScaledComplex total;
    for (std::size_t field_index = 0; field_index < field_count;
         ++field_index) {
      const std::size_t value_index =
          static_cast<std::size_t>(output_index) + output_count * field_index;
      const ScaledComplex value(
          values_real[value_index],
          values_imag == nullptr ? 0.0 : values_imag[value_index]);
      const ScaledComplex coefficient(
          coefficients_real[field_index],
          coefficients_imag == nullptr ? 0.0
                                       : coefficients_imag[field_index]);
      total = add(total, multiply(value, coefficient));
    }
    result_real[output_index] =
        output_component(total.real, total.exponent);
    result_imag[output_index] =
        output_component(total.imag, total.exponent);
    mantissa_real[output_index] = total.real;
    mantissa_imag[output_index] = total.imag;
    exponent[output_index] = static_cast<std::int64_t>(total.exponent);
  }
}

} // namespace drd_field_combine_fp64
