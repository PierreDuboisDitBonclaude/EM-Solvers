#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

namespace drd_gaussian_fp64_scaled {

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
    if (!std::isfinite(magnitude))
      return;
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
                       first.imag + second.imag * alignment, first.exponent);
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

inline ScaledComplex divide(const ScaledComplex &first,
                            const ScaledComplex &second) {
  const double denominator =
      second.real * second.real + second.imag * second.imag;
  return ScaledComplex(
      (first.real * second.real + first.imag * second.imag) / denominator,
      (first.imag * second.real - first.real * second.imag) / denominator,
      first.exponent - second.exponent);
}

inline ScaledComplex sqrt_value(ScaledComplex value) {
  if (value.zero())
    return value;
  if (value.exponent % 2 != 0) {
    value.real *= 2.0;
    value.imag *= 2.0;
    --value.exponent;
  }
  const double magnitude = std::hypot(value.real, value.imag);
  const double real =
      std::sqrt(std::max(0.0, 0.5 * (magnitude + value.real)));
  double imag =
      std::sqrt(std::max(0.0, 0.5 * (magnitude - value.real)));
  if (value.imag < 0.0)
    imag = -imag;
  return ScaledComplex(real, imag, value.exponent / 2);
}

inline ScaledComplex from_log_polar(double log_magnitude, double phase) {
  if (log_magnitude == -std::numeric_limits<double>::infinity())
    return ScaledComplex();
  constexpr double log_two = 0.693147180559945309417232121458176568;
  const double raw_exponent = std::floor(log_magnitude / log_two);
  if (raw_exponent > static_cast<double>(std::numeric_limits<long long>::max()))
    return ScaledComplex(std::cos(phase), std::sin(phase),
                         std::numeric_limits<long long>::max());
  if (raw_exponent < static_cast<double>(std::numeric_limits<long long>::min()))
    return ScaledComplex();
  const long long exponent = static_cast<long long>(raw_exponent);
  const double mantissa =
      std::exp(log_magnitude - static_cast<double>(exponent) * log_two);
  return ScaledComplex(mantissa * std::cos(phase),
                       mantissa * std::sin(phase), exponent);
}

inline double log_magnitude(const ScaledComplex &value) {
  constexpr double log_two = 0.693147180559945309417232121458176568;
  if (value.zero())
    return -std::numeric_limits<double>::infinity();
  return std::log(std::hypot(value.real, value.imag)) +
         static_cast<double>(value.exponent) * log_two;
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

inline void to_complex(const ScaledComplex &value, double &real, double &imag) {
  real = output_component(value.real, value.exponent);
  imag = output_component(value.imag, value.exponent);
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

inline void cross(ScaledComplex *output, const ScaledComplex *first,
                  const ScaledComplex *second) {
  output[0] = subtract(multiply(first[1], second[2]),
                       multiply(first[2], second[1]));
  output[1] = subtract(multiply(first[2], second[0]),
                       multiply(first[0], second[2]));
  output[2] = subtract(multiply(first[0], second[1]),
                       multiply(first[1], second[0]));
}

inline void csp_pair(const ScaledComplex *radius_vector,
                     const ScaledComplex &radius,
                     const ScaledComplex &q1, const ScaledComplex &q2,
                     const double *electric_orientation,
                     const double *magnetic_orientation, double impedance,
                     ScaledComplex *electric, ScaledComplex *magnetic) {
  ScaledComplex electric_vector[3], magnetic_vector[3];
  ScaledComplex electric_dot, magnetic_dot;
  for (int component = 0; component < 3; ++component) {
    electric_vector[component] =
        scale(ScaledComplex(1.0, 0.0), electric_orientation[component]);
    magnetic_vector[component] =
        scale(ScaledComplex(1.0, 0.0), magnetic_orientation[component]);
    electric_dot = add(
        electric_dot,
        scale(radius_vector[component], electric_orientation[component]));
    magnetic_dot = add(
        magnetic_dot,
        scale(radius_vector[component], magnetic_orientation[component]));
  }
  ScaledComplex radius_cross_electric[3], radius_cross_magnetic[3];
  ScaledComplex transverse_electric[3], transverse_magnetic[3];
  cross(radius_cross_electric, radius_vector, electric_vector);
  cross(radius_cross_magnetic, radius_vector, magnetic_vector);
  cross(transverse_electric, radius_cross_electric, radius_vector);
  cross(transverse_magnetic, radius_cross_magnetic, radius_vector);
  const ScaledComplex radius_squared = multiply(radius, radius);
  const ScaledComplex one(1.0, 0.0);
  for (int component = 0; component < 3; ++component) {
    const ScaledComplex electric_radial = multiply(
        scale(radius_vector[component], 2.0), multiply(q1, electric_dot));
    const ScaledComplex electric_transverse =
        multiply(transverse_electric[component], subtract(one, q1));
    const ScaledComplex electric_magnetic_source = multiply(
        divide(radius_cross_magnetic[component], radius), q2);
    electric[component] = subtract(
        divide(add(electric_radial, electric_transverse), radius_squared),
        electric_magnetic_source);

    const ScaledComplex magnetic_radial = multiply(
        scale(radius_vector[component], 2.0), multiply(q1, magnetic_dot));
    const ScaledComplex magnetic_transverse =
        multiply(transverse_magnetic[component], subtract(one, q1));
    const ScaledComplex magnetic_electric_source = multiply(
        divide(radius_cross_electric[component], radius), q2);
    magnetic[component] = scale(
        add(magnetic_electric_source,
            divide(add(magnetic_radial, magnetic_transverse), radius_squared)),
        1.0 / impedance);
  }
}

inline void solve(
    const double *xyz, std::size_t point_count, const double *position,
    const double *rotation, double taper_db, double angle_deg,
    int polarization, bool far_field, double wave_number, double impedance,
    double target_power, const double *nodes, const double *weights,
    std::size_t quadrature_count, const double *normal, bool current,
    bool parallel, double *electric_real, double *electric_imag,
    double *magnetic_real, double *magnetic_imag, double *current_real,
    double *current_imag, double *electric_mantissa_real,
    double *electric_mantissa_imag, std::int64_t *electric_exponent,
    double *magnetic_mantissa_real, double *magnetic_mantissa_imag,
    std::int64_t *magnetic_exponent, double *current_mantissa_real,
    double *current_mantissa_imag, std::int64_t *current_exponent,
    double *normalization, double *unnormalized_power,
    double *normalization_mantissa, std::int64_t *normalization_exponent,
    double *power_mantissa, std::int64_t *power_exponent) {
  constexpr double pi = 3.141592653589793238462643383279502884;
  const double angle = angle_deg * pi / 180.0;
  const double cosine_angle = std::cos(angle);
  const double b =
      (20.0 * std::log((1.0 + cosine_angle) / 2.0) / std::log(10.0) -
       taper_db) /
      (20.0 * wave_number * (1.0 - cosine_angle) / std::log(10.0));

  ScaledComplex power_sum;
  for (std::size_t index = 0; index < quadrature_count; ++index) {
    const double one_plus_node = 1.0 + nodes[index];
    if (weights[index] <= 0.0 || one_plus_node <= 0.0)
      continue;
    const double logarithm =
        std::log(weights[index]) +
        2.0 * wave_number * b * nodes[index] +
        2.0 * std::log(one_plus_node);
    power_sum = add(power_sum, from_log_polar(logarithm, 0.0));
  }
  ScaledComplex unnormalized = scale(power_sum, pi);
  unnormalized = scale(unnormalized, 1.0 / impedance);
  unnormalized = scale(unnormalized, 1.0 / wave_number);
  unnormalized = scale(unnormalized, 1.0 / wave_number);
  const ScaledComplex norm =
      sqrt_value(divide(ScaledComplex(target_power, 0.0), unnormalized));
  *normalization = output_component(norm.real, norm.exponent);
  *unnormalized_power =
      output_component(unnormalized.real, unnormalized.exponent);
  *normalization_mantissa = norm.real;
  *normalization_exponent = static_cast<std::int64_t>(norm.exponent);
  *power_mantissa = unnormalized.real;
  *power_exponent = static_cast<std::int64_t>(unnormalized.exponent);

#pragma omp parallel for schedule(static) if (parallel && point_count > 128)
  for (std::ptrdiff_t point = 0;
       point < static_cast<std::ptrdiff_t>(point_count); ++point) {
    double global[3] = {
        xyz[point] - position[0], xyz[point + point_count] - position[1],
        xyz[point + 2 * point_count] - position[2]};
    double local[3] = {0.0, 0.0, 0.0};
    for (int local_index = 0; local_index < 3; ++local_index)
      for (int global_index = 0; global_index < 3; ++global_index)
        local[local_index] +=
            global[global_index] * rotation[global_index + 3 * local_index];
    const double rho = std::hypot(local[0], local[1]);
    const double radius = std::hypot(rho, local[2]);
    const double cosine_phi = rho == 0.0 ? 1.0 : local[0] / rho;
    const double sine_phi = rho == 0.0 ? 0.0 : local[1] / rho;
    const double cosine_theta = local[2] / radius;
    const double sine_theta = rho / radius;
    ScaledComplex electric_local[3], magnetic_local[3];

    if (far_field) {
      const double theta_vector[3] = {
          cosine_theta * cosine_phi, cosine_theta * sine_phi, -sine_theta};
      const double phi_vector[3] = {-sine_phi, cosine_phi, 0.0};
      ScaledComplex common;
      if (1.0 + cosine_theta > 0.0) {
        const double logarithm =
            log_magnitude(norm) - std::log(wave_number) - std::log(radius) +
            wave_number * b * cosine_theta +
            std::log1p(cosine_theta);
        common = from_log_polar(logarithm, -wave_number * radius);
      }
      ScaledComplex electric_theta, electric_phi;
      if (polarization == 1) {
        electric_theta = scale(common, cosine_phi);
        electric_phi = scale(common, -sine_phi);
      } else if (polarization == 2) {
        electric_theta = scale(common, sine_phi);
        electric_phi = scale(common, cosine_phi);
      } else {
        const ScaledComplex azimuth(
            cosine_phi, polarization == 3 ? -sine_phi : sine_phi);
        electric_theta = scale(multiply(common, azimuth), 1.0 / std::sqrt(2.0));
        electric_phi = multiply(
            electric_theta,
            ScaledComplex(0.0, polarization == 3 ? -1.0 : 1.0));
      }
      for (int component = 0; component < 3; ++component) {
        electric_local[component] = add(
            scale(electric_theta, theta_vector[component]),
            scale(electric_phi, phi_vector[component]));
        const ScaledComplex magnetic_theta =
            scale(electric_phi, -1.0 / impedance);
        const ScaledComplex magnetic_phi =
            scale(electric_theta, 1.0 / impedance);
        magnetic_local[component] = add(
            scale(magnetic_theta, theta_vector[component]),
            scale(magnetic_phi, phi_vector[component]));
      }
    } else {
      ScaledComplex radius_vector[3] = {
          ScaledComplex(local[0], 0.0), ScaledComplex(local[1], 0.0),
          ScaledComplex(local[2], b)};
      ScaledComplex radius_scaled = sqrt_value(add(
          add(multiply(radius_vector[0], radius_vector[0]),
              multiply(radius_vector[1], radius_vector[1])),
          multiply(radius_vector[2], radius_vector[2])));
      const ScaledComplex kr = scale(radius_scaled, wave_number);
      const ScaledComplex inverse = divide(ScaledComplex(1.0, 0.0), kr);
      const ScaledComplex imaginary(0.0, 1.0);
      const ScaledComplex q1 = add(multiply(imaginary, inverse),
                                   multiply(inverse, inverse));
      const ScaledComplex q2 =
          subtract(ScaledComplex(1.0, 0.0), multiply(imaginary, inverse));
      const double electric_x[3] = {1.0, 0.0, 0.0};
      const double magnetic_x[3] = {0.0, 1.0, 0.0};
      const double electric_y[3] = {0.0, 1.0, 0.0};
      const double magnetic_y[3] = {-1.0, 0.0, 0.0};
      ScaledComplex ex[3], hx[3], ey[3], hy[3];
      csp_pair(radius_vector, radius_scaled, q1, q2, electric_x, magnetic_x,
               impedance, ex, hx);
      if (polarization == 1) {
        for (int component = 0; component < 3; ++component) {
          electric_local[component] = ex[component];
          magnetic_local[component] = hx[component];
        }
      } else {
        csp_pair(radius_vector, radius_scaled, q1, q2, electric_y, magnetic_y,
                 impedance, ey, hy);
        const ScaledComplex factor =
            polarization == 2
                ? ScaledComplex(1.0, 0.0)
                : ScaledComplex(0.0, polarization == 3 ? -1.0 : 1.0);
        for (int component = 0; component < 3; ++component) {
          if (polarization == 2) {
            electric_local[component] = ey[component];
            magnetic_local[component] = hy[component];
          } else {
            electric_local[component] = scale(
                add(ex[component], multiply(factor, ey[component])),
                1.0 / std::sqrt(2.0));
            magnetic_local[component] = scale(
                add(hx[component], multiply(factor, hy[component])),
                1.0 / std::sqrt(2.0));
          }
        }
      }
      double radius_real = 0.0, radius_imag = 0.0;
      to_complex(radius_scaled, radius_real, radius_imag);
      const ScaledComplex exponential = from_log_polar(
          wave_number * radius_imag, -wave_number * radius_real);
      const ScaledComplex scalar =
          multiply(norm, divide(exponential, kr));
      for (int component = 0; component < 3; ++component) {
        electric_local[component] =
            multiply(electric_local[component], scalar);
        magnetic_local[component] =
            multiply(magnetic_local[component], scalar);
      }
    }

    ScaledComplex electric[3], magnetic[3];
    for (int global_index = 0; global_index < 3; ++global_index)
      for (int local_index = 0; local_index < 3; ++local_index) {
        electric[global_index] = add(
            electric[global_index],
            scale(electric_local[local_index],
                  rotation[global_index + 3 * local_index]));
        magnetic[global_index] = add(
            magnetic[global_index],
            scale(magnetic_local[local_index],
                  rotation[global_index + 3 * local_index]));
      }

    ScaledComplex surface_current[3];
    if (current) {
      double unit_normal[3] = {
          normal[point], normal[point + point_count],
          normal[point + 2 * point_count]};
      const double normal_length = std::hypot(
          std::hypot(unit_normal[0], unit_normal[1]), unit_normal[2]);
      for (double &component : unit_normal)
        component /= normal_length;
      surface_current[0] = scale(
          subtract(scale(magnetic[2], unit_normal[1]),
                   scale(magnetic[1], unit_normal[2])),
          2.0);
      surface_current[1] = scale(
          subtract(scale(magnetic[0], unit_normal[2]),
                   scale(magnetic[2], unit_normal[0])),
          2.0);
      surface_current[2] = scale(
          subtract(scale(magnetic[1], unit_normal[0]),
                   scale(magnetic[0], unit_normal[1])),
          2.0);
    }
    for (int component = 0; component < 3; ++component) {
      const std::size_t index =
          static_cast<std::size_t>(point) + point_count * component;
      store(electric[component], index, electric_real, electric_imag,
            electric_mantissa_real, electric_mantissa_imag,
            electric_exponent);
      store(magnetic[component], index, magnetic_real, magnetic_imag,
            magnetic_mantissa_real, magnetic_mantissa_imag,
            magnetic_exponent);
      store(surface_current[component], index, current_real, current_imag,
            current_mantissa_real, current_mantissa_imag, current_exponent);
    }
  }
}

} // namespace drd_gaussian_fp64_scaled
