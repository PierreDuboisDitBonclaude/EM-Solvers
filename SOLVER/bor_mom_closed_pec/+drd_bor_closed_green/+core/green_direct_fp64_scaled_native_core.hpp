#pragma once

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

namespace drd_green_direct_fp64_scaled {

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

inline ScaledComplex negate(ScaledComplex value) {
  value.real = -value.real;
  value.imag = -value.imag;
  return value;
}

inline ScaledComplex subtract(ScaledComplex first, ScaledComplex second) {
  return add(first, negate(second));
}

inline ScaledComplex multiply(const ScaledComplex &first,
                              const ScaledComplex &second) {
  if (first.zero() || second.zero())
    return ScaledComplex();
  return ScaledComplex(first.real * second.real - first.imag * second.imag,
                       first.real * second.imag + first.imag * second.real,
                       first.exponent + second.exponent);
}

inline ScaledComplex scale(const ScaledComplex &value, double factor) {
  if (value.zero() || factor == 0.0)
    return ScaledComplex();
  int shift = 0;
  const double mantissa = std::frexp(factor, &shift);
  return ScaledComplex(value.real * mantissa, value.imag * mantissa,
                       value.exponent + shift);
}

inline ScaledComplex divide(const ScaledComplex &value, double divisor) {
  int shift = 0;
  const double mantissa = std::frexp(divisor, &shift);
  return ScaledComplex(value.real / mantissa, value.imag / mantissa,
                       value.exponent - shift);
}

inline ScaledComplex cis(double angle) {
  return ScaledComplex(std::cos(angle), std::sin(angle));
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

inline void store(const ScaledComplex &value, std::size_t index,
                  double *output_real, double *output_imag,
                  double *mantissa_real, double *mantissa_imag,
                  std::int64_t *exponent) {
  output_real[index] = output_component(value.real, value.exponent);
  output_imag[index] = output_component(value.imag, value.exponent);
  mantissa_real[index] = value.real;
  mantissa_imag[index] = value.imag;
  exponent[index] = static_cast<std::int64_t>(value.exponent);
}

inline bool solve(
    const double *source_xyz, const double *current_real,
    const double *current_imag, const double *source_mantissa_real,
    const double *source_mantissa_imag,
    const std::int64_t *source_exponent, const double *weight,
    const double *target_xyz, const double *normal, std::size_t source_count,
    std::size_t target_count, double frequency, double wave_number,
    double permeability, bool calculate_electric, bool calculate_current,
    bool parallel, double *electric_real, double *electric_imag,
    double *magnetic_real, double *magnetic_imag, double *current_out_real,
    double *current_out_imag, double *electric_mantissa_real,
    double *electric_mantissa_imag, std::int64_t *electric_exponent,
    double *magnetic_mantissa_real, double *magnetic_mantissa_imag,
    std::int64_t *magnetic_exponent, double *current_mantissa_real,
    double *current_mantissa_imag, std::int64_t *current_exponent) {
  const double pi = std::acos(-1.0);
  ScaledComplex electric_factor(0.0, -1.0);
  electric_factor = scale(electric_factor, 2.0);
  electric_factor = scale(electric_factor, pi);
  electric_factor = scale(electric_factor, frequency);
  electric_factor = scale(electric_factor, permeability);
  std::atomic<bool> coincident(false);

#pragma omp parallel for schedule(static) if (parallel && target_count > 1)
  for (std::ptrdiff_t target_index = 0;
       target_index < static_cast<std::ptrdiff_t>(target_count);
       ++target_index) {
    ScaledComplex electric_sum[3];
    ScaledComplex magnetic_sum[3];

    for (std::size_t source_index = 0; source_index < source_count;
         ++source_index) {
      double displacement[3];
      double distance_squared = 0.0;
      for (int component = 0; component < 3; ++component) {
        displacement[component] =
            target_xyz[target_index + target_count * component] -
            source_xyz[source_index + source_count * component];
        distance_squared += displacement[component] * displacement[component];
      }
      const double distance = std::sqrt(distance_squared);
      if (distance == 0.0) {
        coincident.store(true, std::memory_order_relaxed);
        continue;
      }
      const double unit[3] = {displacement[0] / distance,
                              displacement[1] / distance,
                              displacement[2] / distance};
      const double wave_distance = wave_number * distance;
      ScaledComplex phase = cis(-wave_distance);
      phase = divide(phase, 4.0);
      phase = divide(phase, pi);

      const ScaledComplex one_i_kr = add(
          ScaledComplex(1.0, 0.0),
          scale(ScaledComplex(0.0, 1.0), wave_distance));
      ScaledComplex gradient_base = negate(multiply(phase, one_i_kr));
      gradient_base = divide(gradient_base, distance);
      gradient_base = divide(gradient_base, distance);
      const ScaledComplex gradient[3] = {
          scale(gradient_base, unit[0]),
          scale(gradient_base, unit[1]),
          scale(gradient_base, unit[2])};

      ScaledComplex source_current[3];
      for (int component = 0; component < 3; ++component) {
        const std::size_t index =
            source_index + source_count * static_cast<std::size_t>(component);
        if (source_mantissa_real != nullptr)
          source_current[component] = ScaledComplex(
              source_mantissa_real[index],
              source_mantissa_imag == nullptr ? 0.0
                                              : source_mantissa_imag[index],
              static_cast<long long>(source_exponent[index]));
        else
          source_current[component] = ScaledComplex(
              current_real[index],
              current_imag == nullptr ? 0.0 : current_imag[index]);
      }
      const double area = weight[source_index];
      magnetic_sum[0] = add(
          magnetic_sum[0],
          scale(subtract(multiply(gradient[1], source_current[2]),
                         multiply(gradient[2], source_current[1])),
                area));
      magnetic_sum[1] = add(
          magnetic_sum[1],
          scale(subtract(multiply(gradient[2], source_current[0]),
                         multiply(gradient[0], source_current[2])),
                area));
      magnetic_sum[2] = add(
          magnetic_sum[2],
          scale(subtract(multiply(gradient[0], source_current[1]),
                         multiply(gradient[1], source_current[0])),
                area));

      if (calculate_electric) {
        const ScaledComplex green = divide(phase, distance);
        const ScaledComplex scaled_kr(wave_distance, 0.0);
        ScaledComplex second_factor = subtract(
            ScaledComplex(2.0, 0.0), multiply(scaled_kr, scaled_kr));
        second_factor = add(
            second_factor,
            scale(ScaledComplex(0.0, 1.0), 2.0 * wave_distance));
        ScaledComplex second_derivative = multiply(phase, second_factor);
        second_derivative = divide(second_derivative, distance);
        second_derivative = divide(second_derivative, distance);
        second_derivative = divide(second_derivative, distance);
        const ScaledComplex radial_derivative =
            divide(gradient_base, distance);

        ScaledComplex radial_current;
        for (int component = 0; component < 3; ++component)
          radial_current = add(
              radial_current,
              scale(source_current[component], unit[component]));
        for (int component = 0; component < 3; ++component) {
          const ScaledComplex radial_vector =
              scale(radial_current, unit[component]);
          const ScaledComplex transverse =
              subtract(source_current[component], radial_vector);
          const ScaledComplex hessian = add(
              multiply(second_derivative, radial_vector),
              multiply(radial_derivative, transverse));
          ScaledComplex scaled_hessian = divide(hessian, wave_number);
          scaled_hessian = divide(scaled_hessian, wave_number);
          const ScaledComplex dyadic = add(
              multiply(green, source_current[component]), scaled_hessian);
          electric_sum[component] = add(
              electric_sum[component], scale(dyadic, area));
        }
      }
    }

    ScaledComplex electric[3];
    ScaledComplex target_current[3];
    for (int component = 0; component < 3; ++component)
      electric[component] = calculate_electric
                                ? multiply(electric_sum[component],
                                           electric_factor)
                                : ScaledComplex();
    if (calculate_current) {
      const double n[3] = {normal[target_index],
                           normal[target_index + target_count],
                           normal[target_index + 2 * target_count]};
      target_current[0] = scale(
          subtract(scale(magnetic_sum[2], n[1]),
                   scale(magnetic_sum[1], n[2])),
          2.0);
      target_current[1] = scale(
          subtract(scale(magnetic_sum[0], n[2]),
                   scale(magnetic_sum[2], n[0])),
          2.0);
      target_current[2] = scale(
          subtract(scale(magnetic_sum[1], n[0]),
                   scale(magnetic_sum[0], n[1])),
          2.0);
    }

    for (int component = 0; component < 3; ++component) {
      const std::size_t index =
          static_cast<std::size_t>(target_index) +
          target_count * static_cast<std::size_t>(component);
      store(electric[component], index, electric_real, electric_imag,
            electric_mantissa_real, electric_mantissa_imag,
            electric_exponent);
      store(magnetic_sum[component], index, magnetic_real, magnetic_imag,
            magnetic_mantissa_real, magnetic_mantissa_imag,
            magnetic_exponent);
      store(target_current[component], index, current_out_real,
            current_out_imag, current_mantissa_real,
            current_mantissa_imag, current_exponent);
    }
  }
  return !coincident.load(std::memory_order_relaxed);
}

} // namespace drd_green_direct_fp64_scaled
