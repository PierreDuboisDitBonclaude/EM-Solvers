#include <cuda_runtime.h>
#include "green_scaled_arithmetic.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <stdexcept>

#if defined(_WIN32)
#define DRD_EXPORT extern "C" __declspec(dllexport)
#else
#define DRD_EXPORT extern "C"
#endif

namespace {

struct ScaledComplex {
  double real;
  double imag;
  long long exponent;
};

__device__ ScaledComplex scaled_normalize(double real, double imag,
                                           long long exponent) {
  const double magnitude = hypot(real, imag);
  if (magnitude == 0.0)
    return {0.0, 0.0, 0};
  int shift = 0;
  frexp(magnitude, &shift);
  return {ldexp(real, -shift), ldexp(imag, -shift), exponent + shift};
}

__device__ ScaledComplex scaled_from_double(double real,
                                             double imag = 0.0) {
  return scaled_normalize(real, imag, 0);
}

__device__ bool scaled_is_zero(const ScaledComplex &value) {
  return value.real == 0.0 && value.imag == 0.0;
}

__device__ ScaledComplex scaled_add(ScaledComplex first,
                                     ScaledComplex second) {
  if (scaled_is_zero(first))
    return second;
  if (scaled_is_zero(second))
    return first;
  if (first.exponent < second.exponent) {
    const ScaledComplex temporary = first;
    first = second;
    second = temporary;
  }
  const long long difference = first.exponent - second.exponent;
  if (difference > 1074)
    return first;
  const double alignment = ldexp(1.0, -static_cast<int>(difference));
  return scaled_normalize(first.real + second.real * alignment,
                          first.imag + second.imag * alignment,
                          first.exponent);
}

__device__ ScaledComplex scaled_negate(ScaledComplex value) {
  value.real = -value.real;
  value.imag = -value.imag;
  return value;
}

__device__ ScaledComplex scaled_subtract(ScaledComplex first,
                                          ScaledComplex second) {
  return scaled_add(first, scaled_negate(second));
}

__device__ ScaledComplex scaled_multiply(ScaledComplex first,
                                          ScaledComplex second) {
  if (scaled_is_zero(first) || scaled_is_zero(second))
    return {0.0, 0.0, 0};
  return scaled_normalize(first.real * second.real - first.imag * second.imag,
                          first.real * second.imag + first.imag * second.real,
                          first.exponent + second.exponent);
}

__device__ ScaledComplex scaled_scale(ScaledComplex value, double factor) {
  if (scaled_is_zero(value) || factor == 0.0)
    return {0.0, 0.0, 0};
  int shift = 0;
  const double mantissa = frexp(factor, &shift);
  return scaled_normalize(value.real * mantissa, value.imag * mantissa,
                          value.exponent + shift);
}

__device__ ScaledComplex scaled_divide(ScaledComplex value,
                                        double divisor) {
  int shift = 0;
  const double mantissa = frexp(divisor, &shift);
  return scaled_normalize(value.real / mantissa, value.imag / mantissa,
                          value.exponent - shift);
}

__device__ ScaledComplex scaled_cis(double angle) {
  double sine = 0.0;
  double cosine = 0.0;
  sincos(angle, &sine, &cosine);
  return scaled_from_double(cosine, sine);
}

__device__ double scaled_to_double(double mantissa, long long exponent) {
  if (mantissa == 0.0)
    return 0.0;
  if (exponent > 1024)
    return copysign(HUGE_VAL, mantissa);
  if (exponent < -1074)
    return copysign(0.0, mantissa);
  return ldexp(mantissa, static_cast<int>(exponent));
}

__device__ void two_sum(double first, double second, double &sum,
                        double &error) {
  sum = first + second;
  const double second_virtual = sum - first;
  const double first_virtual = sum - second_virtual;
  error = (first - first_virtual) + (second - second_virtual);
}

__device__ void two_product(double first, double second, double &product,
                            double &error) {
  product = first * second;
  error = fma(first, second, -product);
}

template<int L> struct Expansion { double limb[L]; long long exponent; };
template<int L> using DeviceMantissa=drd_green_scaled::Expansion<L>;
template<int L> using DeviceScaled=drd_green_scaled::Scaled<DeviceMantissa<L>>;
template<int L> __device__ DeviceScaled<L> scaled_value(const Expansion<L>& a) {
  DeviceMantissa<L> m;
  for(int j=0;j<L;++j) m.x[j]=a.limb[j];
  return DeviceScaled<L>(m,a.exponent);
}
template<int L> __device__ Expansion<L> expansion_value(DeviceScaled<L> a) {
  Expansion<L> v; v.exponent=a.e;
  for(int j=0;j<L;++j) v.limb[j]=a.m.x[j];
  return v;
}
template<int L> __device__ Expansion<L> expansion_zero() { return expansion_value(DeviceScaled<L>(0)); }
template<int L> __device__ Expansion<L> expansion_from_double(double x) { return expansion_value(DeviceScaled<L>(x)); }
template<int L> __device__ bool expansion_is_zero(const Expansion<L>& a) { return scaled_value(a).zero(); }
template<int L> __device__ Expansion<L> expansion_add(const Expansion<L>& a,const Expansion<L>& b) {
  return expansion_value(scaled_value(a)+scaled_value(b));
}
template<int L> __device__ Expansion<L> expansion_negate(Expansion<L> a) {
  for(int j=0;j<L;++j) a.limb[j]=-a.limb[j]; return a;
}
template<int L> __device__ Expansion<L> expansion_subtract(const Expansion<L>& a,const Expansion<L>& b) {
  return expansion_value(scaled_value(a)-scaled_value(b));
}
template<int L> __device__ Expansion<L> expansion_multiply(const Expansion<L>& a,const Expansion<L>& b) {
  return expansion_value(scaled_value(a)*scaled_value(b));
}
template<int L> __device__ Expansion<L> expansion_scale(const Expansion<L>& a,double b) {
  return expansion_multiply(a,expansion_from_double<L>(b));
}
template<int L> __device__ Expansion<L> expansion_divide(const Expansion<L>& a,const Expansion<L>& b) {
  return expansion_value(scaled_value(a)/scaled_value(b));
}
template<int L> __device__ Expansion<L> expansion_divide_double(const Expansion<L>& a,double b) {
  return expansion_divide(a,expansion_from_double<L>(b));
}
template<int L> __device__ double expansion_to_double(const Expansion<L>& a) {
  double m=0; for(int j=0;j<L;++j) m+=a.limb[j];
  return ldexp(m,static_cast<int>(a.exponent));
}
template<int L> __device__ Expansion<L> expansion_sqrt(const Expansion<L>& a) {
  return expansion_value(drd_green_scaled::root(scaled_value(a)));
}
template<int L> __device__ Expansion<L> half_pi_expansion() {
  return expansion_value(DeviceScaled<L>(drd_green_scaled::Ops<DeviceMantissa<L>>::pi2(),0));
}
template<int L> __device__ Expansion<L> pi_expansion() { return expansion_scale(half_pi_expansion<L>(),2); }
template<int L> __device__ void expansion_sincos(const Expansion<L>& a,Expansion<L>& s,Expansion<L>& c) {
  const auto value=drd_green_scaled::cis(scaled_value(a));
  s=expansion_value(value.i); c=expansion_value(value.r);
}
template<int L> __device__ void expansion_add_term(Expansion<L>& a,double t) {
  a=expansion_add(a,expansion_from_double<L>(t));
}
template<int L> __device__ void expansion_distill(Expansion<L>& a) {
  a=expansion_value(scaled_value(a));
}

template <int LimbCount> struct ExpansionComplex {
  Expansion<LimbCount> real;
  Expansion<LimbCount> imag;
};

template <int LimbCount>
__device__ ExpansionComplex<LimbCount> complex_zero() {
  return {expansion_zero<LimbCount>(), expansion_zero<LimbCount>()};
}

template <int LimbCount>
__device__ ExpansionComplex<LimbCount> complex_from_double(
    double real, double imag = 0.0) {
  return {expansion_from_double<LimbCount>(real),
          expansion_from_double<LimbCount>(imag)};
}

template <int LimbCount>
__device__ ExpansionComplex<LimbCount> complex_add(
    const ExpansionComplex<LimbCount> &first,
    const ExpansionComplex<LimbCount> &second) {
  return {expansion_add(first.real, second.real),
          expansion_add(first.imag, second.imag)};
}

template <int LimbCount>
__device__ ExpansionComplex<LimbCount> complex_subtract(
    const ExpansionComplex<LimbCount> &first,
    const ExpansionComplex<LimbCount> &second) {
  return {expansion_subtract(first.real, second.real),
          expansion_subtract(first.imag, second.imag)};
}

template <int LimbCount>
__device__ ExpansionComplex<LimbCount> complex_negate(
    ExpansionComplex<LimbCount> value) {
  value.real = expansion_negate(value.real);
  value.imag = expansion_negate(value.imag);
  return value;
}

template <int LimbCount>
__device__ ExpansionComplex<LimbCount> complex_multiply(
    const ExpansionComplex<LimbCount> &first,
    const ExpansionComplex<LimbCount> &second) {
  return {expansion_subtract(expansion_multiply(first.real, second.real),
                             expansion_multiply(first.imag, second.imag)),
          expansion_add(expansion_multiply(first.real, second.imag),
                        expansion_multiply(first.imag, second.real))};
}

template <int LimbCount>
__device__ ExpansionComplex<LimbCount> complex_scale(
    const ExpansionComplex<LimbCount> &value,
    const Expansion<LimbCount> &factor) {
  return {expansion_multiply(value.real, factor),
          expansion_multiply(value.imag, factor)};
}

template <int LimbCount>
__device__ ExpansionComplex<LimbCount> complex_scale_double(
    const ExpansionComplex<LimbCount> &value, double factor) {
  return {expansion_scale(value.real, factor),
          expansion_scale(value.imag, factor)};
}

template <int LimbCount>
__device__ ExpansionComplex<LimbCount> complex_divide_real(
    const ExpansionComplex<LimbCount> &value,
    const Expansion<LimbCount> &divisor) {
  return {expansion_divide(value.real, divisor),
          expansion_divide(value.imag, divisor)};
}

template <int LimbCount>
__device__ ExpansionComplex<LimbCount> complex_cis(
    const Expansion<LimbCount> &angle) {
  Expansion<LimbCount> sine;
  Expansion<LimbCount> cosine;
  expansion_sincos(angle, sine, cosine);
  return {cosine, sine};
}

__device__ void store_scaled(
    const ScaledComplex &value, long long index, double *visible_real,
    double *visible_imag, double *components_real, double *components_imag,
    long long *exponents) {
  visible_real[index] = scaled_to_double(value.real, value.exponent);
  visible_imag[index] = scaled_to_double(value.imag, value.exponent);
  components_real[index] = value.real;
  components_imag[index] = value.imag;
  exponents[index] = value.exponent;
}

template <int LimbCount>
__device__ void store_expansion(
    const ExpansionComplex<LimbCount> &value, long long index,
    long long vector_count, double *visible_real, double *visible_imag,
    double *components_real, double *components_imag,
    double *real_exponent=nullptr,double *imag_exponent=nullptr) {
  visible_real[index] = expansion_to_double(value.real);
  visible_imag[index] = expansion_to_double(value.imag);
#pragma unroll
  for (int limb = 0; limb < LimbCount; ++limb) {
    components_real[index + vector_count * limb] = ldexp(value.real.limb[limb],static_cast<int>(value.real.exponent));
    components_imag[index + vector_count * limb] = ldexp(value.imag.limb[limb],static_cast<int>(value.imag.exponent));
  }
  if(real_exponent && imag_exponent) {
    drd_green_scaled::Output out{components_real,components_imag,real_exponent,imag_exponent,vector_count,LimbCount};
    drd_green_scaled::store_real(scaled_value(value.real),out,index,false);
    drd_green_scaled::store_real(scaled_value(value.imag),out,index,true);
  }
}

#include "green_compat_cuda_arithmetic.cuh"

__global__ void green_scaled_kernel(
    const double *source_xyz, const double *current_real,
    const double *current_imag, const double *current_components_real,
    const double *current_components_imag,
    const long long *current_exponent, const double *weight,
    const double *target_xyz, const double *normal, long long source_count,
    long long target_count, double frequency, double wave_number,
    double permeability, bool calculate_electric, bool calculate_magnetic,
    bool calculate_current, double *electric_real, double *electric_imag,
    double *magnetic_real, double *magnetic_imag, double *current_out_real,
    double *current_out_imag, double *electric_components_real,
    double *electric_components_imag, double *magnetic_components_real,
    double *magnetic_components_imag, double *current_components_out_real,
    double *current_components_out_imag, long long *electric_exponent,
    long long *magnetic_exponent, long long *current_out_exponent,
    int *coincident) {
  const long long target_index =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (target_index >= target_count)
    return;
  ScaledComplex electric_sum[3] = {{0.0, 0.0, 0}, {0.0, 0.0, 0},
                                   {0.0, 0.0, 0}};
  ScaledComplex magnetic_sum[3] = {{0.0, 0.0, 0}, {0.0, 0.0, 0},
                                   {0.0, 0.0, 0}};
  const double pi = 3.141592653589793238462643383279502884;
  for (long long source_index = 0; source_index < source_count;
       ++source_index) {
    double displacement[3];
    double distance_squared = 0.0;
    for (int component = 0; component < 3; ++component) {
      displacement[component] =
          target_xyz[target_index + target_count * component] -
          source_xyz[source_index + source_count * component];
      distance_squared += displacement[component] * displacement[component];
    }
    const double distance = sqrt(distance_squared);
    if (distance == 0.0) {
      atomicExch(coincident, 1);
      continue;
    }
    const double direction[3] = {displacement[0] / distance,
                                 displacement[1] / distance,
                                 displacement[2] / distance};
    const double kr = wave_number * distance;
    ScaledComplex phase = scaled_cis(-kr);
    phase = scaled_divide(phase, 4.0);
    phase = scaled_divide(phase, pi);
    ScaledComplex one_i_kr = scaled_from_double(1.0, kr);
    ScaledComplex g1 = scaled_negate(scaled_multiply(phase, one_i_kr));
    g1 = scaled_divide(g1, distance_squared);
    ScaledComplex gradient[3] = {
        scaled_scale(g1, direction[0]), scaled_scale(g1, direction[1]),
        scaled_scale(g1, direction[2])};
    ScaledComplex current[3];
    for (int component = 0; component < 3; ++component) {
      const long long index = source_index + source_count * component;
      if (current_components_real != nullptr)
        current[component] = scaled_normalize(
            current_components_real[index], current_components_imag[index],
            current_exponent[index]);
      else
        current[component] =
            scaled_from_double(current_real[index], current_imag[index]);
    }
    const double area = weight[source_index];
    if (calculate_magnetic || calculate_current) {
      magnetic_sum[0] = scaled_add(
          magnetic_sum[0],
          scaled_scale(
              scaled_subtract(scaled_multiply(gradient[1], current[2]),
                              scaled_multiply(gradient[2], current[1])),
              area));
      magnetic_sum[1] = scaled_add(
          magnetic_sum[1],
          scaled_scale(
              scaled_subtract(scaled_multiply(gradient[2], current[0]),
                              scaled_multiply(gradient[0], current[2])),
              area));
      magnetic_sum[2] = scaled_add(
          magnetic_sum[2],
          scaled_scale(
              scaled_subtract(scaled_multiply(gradient[0], current[1]),
                              scaled_multiply(gradient[1], current[0])),
              area));
    }
    if (calculate_electric) {
      const ScaledComplex green = scaled_divide(phase, distance);
      const ScaledComplex kr_value = scaled_from_double(kr);
      ScaledComplex second_factor = scaled_subtract(
          scaled_from_double(2.0), scaled_multiply(kr_value, kr_value));
      second_factor = scaled_add(second_factor, scaled_from_double(0.0, 2.0 * kr));
      ScaledComplex second_derivative =
          scaled_multiply(phase, second_factor);
      second_derivative = scaled_divide(second_derivative, distance);
      second_derivative = scaled_divide(second_derivative, distance);
      second_derivative = scaled_divide(second_derivative, distance);
      const ScaledComplex derivative = scaled_divide(g1, distance);
      ScaledComplex radial = {0.0, 0.0, 0};
      for (int component = 0; component < 3; ++component)
        radial = scaled_add(radial,
                            scaled_scale(current[component], direction[component]));
      for (int component = 0; component < 3; ++component) {
        const ScaledComplex radial_vector =
            scaled_scale(radial, direction[component]);
        const ScaledComplex transverse =
            scaled_subtract(current[component], radial_vector);
        const ScaledComplex hessian = scaled_add(
            scaled_multiply(second_derivative, radial_vector),
            scaled_multiply(derivative, transverse));
        ScaledComplex scaled_hessian = scaled_divide(hessian, wave_number);
        scaled_hessian = scaled_divide(scaled_hessian, wave_number);
        const ScaledComplex dyadic = scaled_add(
            scaled_multiply(green, current[component]), scaled_hessian);
        electric_sum[component] = scaled_add(
            electric_sum[component], scaled_scale(dyadic, area));
      }
    }
  }
  ScaledComplex electric_factor = scaled_from_double(0.0, -1.0);
  electric_factor = scaled_scale(electric_factor, 2.0);
  electric_factor = scaled_scale(electric_factor, pi);
  electric_factor = scaled_scale(electric_factor, frequency);
  electric_factor = scaled_scale(electric_factor, permeability);
  ScaledComplex electric[3] = {{0.0, 0.0, 0}, {0.0, 0.0, 0},
                               {0.0, 0.0, 0}};
  ScaledComplex target_current[3] = {{0.0, 0.0, 0}, {0.0, 0.0, 0},
                                     {0.0, 0.0, 0}};
  if (calculate_electric)
    for (int component = 0; component < 3; ++component)
      electric[component] =
          scaled_multiply(electric_sum[component], electric_factor);
  if (calculate_current) {
    const double n[3] = {normal[target_index],
                         normal[target_index + target_count],
                         normal[target_index + 2 * target_count]};
    target_current[0] = scaled_scale(
        scaled_subtract(scaled_scale(magnetic_sum[2], n[1]),
                        scaled_scale(magnetic_sum[1], n[2])),
        2.0);
    target_current[1] = scaled_scale(
        scaled_subtract(scaled_scale(magnetic_sum[0], n[2]),
                        scaled_scale(magnetic_sum[2], n[0])),
        2.0);
    target_current[2] = scaled_scale(
        scaled_subtract(scaled_scale(magnetic_sum[1], n[0]),
                        scaled_scale(magnetic_sum[0], n[1])),
        2.0);
  }
  for (int component = 0; component < 3; ++component) {
    const long long index = target_index + target_count * component;
    store_scaled(electric[component], index, electric_real, electric_imag,
                 electric_components_real, electric_components_imag,
                 electric_exponent);
    store_scaled(magnetic_sum[component], index, magnetic_real, magnetic_imag,
                 magnetic_components_real, magnetic_components_imag,
                 magnetic_exponent);
    store_scaled(target_current[component], index, current_out_real,
                 current_out_imag, current_components_out_real,
                 current_components_out_imag, current_out_exponent);
  }
}

template <int LimbCount>
__global__ void green_expansion_kernel(
    const double *source_xyz, const double *current_real,
    const double *current_imag, const double *current_components_real,
    const double *current_components_imag, const double *weight,
    const double *target_xyz, const double *normal, long long source_count,
    long long target_count, double frequency, double wave_number,
    double permeability, bool calculate_electric, bool calculate_magnetic,
    bool calculate_current, double *electric_real, double *electric_imag,
    double *magnetic_real, double *magnetic_imag, double *current_out_real,
    double *current_out_imag, double *electric_components_real,
    double *electric_components_imag, double *magnetic_components_real,
    double *magnetic_components_imag, double *current_components_out_real,
    double *current_components_out_imag, int *coincident) {
  const long long target_index =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (target_index >= target_count)
    return;
  ExpansionComplex<LimbCount> electric_sum[3] = {
      complex_zero<LimbCount>(), complex_zero<LimbCount>(),
      complex_zero<LimbCount>()};
  ExpansionComplex<LimbCount> magnetic_sum[3] = {
      complex_zero<LimbCount>(), complex_zero<LimbCount>(),
      complex_zero<LimbCount>()};
  const Expansion<LimbCount> pi = pi_expansion<LimbCount>();
  const Expansion<LimbCount> four_pi = expansion_scale(pi, 4.0);
  const Expansion<LimbCount> k =
      expansion_from_double<LimbCount>(wave_number);
  const Expansion<LimbCount> k_squared = expansion_multiply(k, k);
  for (long long source_index = 0; source_index < source_count;
       ++source_index) {
    Expansion<LimbCount> displacement[3];
    Expansion<LimbCount> distance_squared = expansion_zero<LimbCount>();
    for (int component = 0; component < 3; ++component) {
      displacement[component] = expansion_subtract(
          expansion_from_double<LimbCount>(
              target_xyz[target_index + target_count * component]),
          expansion_from_double<LimbCount>(
              source_xyz[source_index + source_count * component]));
      distance_squared = expansion_add(
          distance_squared,
          expansion_multiply(displacement[component],
                             displacement[component]));
    }
    if (expansion_is_zero(distance_squared)) {
      atomicExch(coincident, 1);
      continue;
    }
    const Expansion<LimbCount> distance =
        expansion_sqrt(distance_squared);
    Expansion<LimbCount> direction[3];
    for (int component = 0; component < 3; ++component)
      direction[component] =
          expansion_divide(displacement[component], distance);
    const Expansion<LimbCount> kr = expansion_multiply(k, distance);
    ExpansionComplex<LimbCount> phase =
        complex_cis(expansion_negate(kr));
    phase = complex_divide_real(phase, four_pi);
    const ExpansionComplex<LimbCount> one_i_kr = {
        expansion_from_double<LimbCount>(1.0), kr};
    ExpansionComplex<LimbCount> g1 = complex_negate(
        complex_multiply(phase, one_i_kr));
    g1 = complex_divide_real(g1, distance_squared);
    ExpansionComplex<LimbCount> gradient[3];
    for (int component = 0; component < 3; ++component)
      gradient[component] = complex_scale(g1, direction[component]);
    ExpansionComplex<LimbCount> current[3];
    for (int component = 0; component < 3; ++component) {
      const long long index = source_index + source_count * component;
      if (current_components_real != nullptr) {
        current[component] = complex_zero<LimbCount>();
#pragma unroll
        for (int limb = 0; limb < LimbCount; ++limb) {
          current[component].real.limb[limb] =
              current_components_real[index + source_count * 3 * limb];
          current[component].imag.limb[limb] =
              current_components_imag[index + source_count * 3 * limb];
        }
      } else {
        current[component] = complex_from_double<LimbCount>(
            current_real[index], current_imag[index]);
      }
    }
    const Expansion<LimbCount> area =
        expansion_from_double<LimbCount>(weight[source_index]);
    if (calculate_magnetic || calculate_current) {
      magnetic_sum[0] = complex_add(
          magnetic_sum[0],
          complex_scale(
              complex_subtract(complex_multiply(gradient[1], current[2]),
                               complex_multiply(gradient[2], current[1])),
              area));
      magnetic_sum[1] = complex_add(
          magnetic_sum[1],
          complex_scale(
              complex_subtract(complex_multiply(gradient[2], current[0]),
                               complex_multiply(gradient[0], current[2])),
              area));
      magnetic_sum[2] = complex_add(
          magnetic_sum[2],
          complex_scale(
              complex_subtract(complex_multiply(gradient[0], current[1]),
                               complex_multiply(gradient[1], current[0])),
              area));
    }
    if (calculate_electric) {
      const ExpansionComplex<LimbCount> green =
          complex_divide_real(phase, distance);
      Expansion<LimbCount> second_real = expansion_subtract(
          expansion_from_double<LimbCount>(2.0),
          expansion_multiply(kr, kr));
      const ExpansionComplex<LimbCount> second_factor = {
          second_real, expansion_scale(kr, 2.0)};
      ExpansionComplex<LimbCount> second_derivative =
          complex_multiply(phase, second_factor);
      second_derivative = complex_divide_real(
          second_derivative,
          expansion_multiply(distance_squared, distance));
      const ExpansionComplex<LimbCount> derivative =
          complex_divide_real(g1, distance);
      ExpansionComplex<LimbCount> radial = complex_zero<LimbCount>();
      for (int component = 0; component < 3; ++component)
        radial = complex_add(
            radial, complex_scale(current[component], direction[component]));
      for (int component = 0; component < 3; ++component) {
        const ExpansionComplex<LimbCount> radial_vector =
            complex_scale(radial, direction[component]);
        const ExpansionComplex<LimbCount> transverse =
            complex_subtract(current[component], radial_vector);
        const ExpansionComplex<LimbCount> hessian = complex_add(
            complex_multiply(second_derivative, radial_vector),
            complex_multiply(derivative, transverse));
        const ExpansionComplex<LimbCount> dyadic = complex_add(
            complex_multiply(green, current[component]),
            complex_divide_real(hessian, k_squared));
        electric_sum[component] = complex_add(
            electric_sum[component], complex_scale(dyadic, area));
      }
    }
  }
  ExpansionComplex<LimbCount> electric_factor =
      complex_from_double<LimbCount>(0.0, -1.0);
  electric_factor = complex_scale_double(electric_factor, 2.0);
  electric_factor = complex_scale(electric_factor, pi);
  electric_factor = complex_scale(
      electric_factor, expansion_from_double<LimbCount>(frequency));
  electric_factor = complex_scale(
      electric_factor, expansion_from_double<LimbCount>(permeability));
  ExpansionComplex<LimbCount> electric[3] = {
      complex_zero<LimbCount>(), complex_zero<LimbCount>(),
      complex_zero<LimbCount>()};
  ExpansionComplex<LimbCount> target_current[3] = {
      complex_zero<LimbCount>(), complex_zero<LimbCount>(),
      complex_zero<LimbCount>()};
  if (calculate_electric)
    for (int component = 0; component < 3; ++component)
      electric[component] =
          complex_multiply(electric_sum[component], electric_factor);
  if (calculate_current) {
    Expansion<LimbCount> n[3];
    for (int component = 0; component < 3; ++component)
      n[component] = expansion_from_double<LimbCount>(
          normal[target_index + target_count * component]);
    Expansion<LimbCount> length=expansion_zero<LimbCount>();
    for(int component=0;component<3;++component)
      length=expansion_add(length,expansion_multiply(n[component],n[component]));
    length=expansion_sqrt(length);
    for(int component=0;component<3;++component)
      n[component]=expansion_divide(n[component],length);
    target_current[0] = complex_scale_double(
        complex_subtract(complex_scale(magnetic_sum[2], n[1]),
                         complex_scale(magnetic_sum[1], n[2])),
        2.0);
    target_current[1] = complex_scale_double(
        complex_subtract(complex_scale(magnetic_sum[0], n[2]),
                         complex_scale(magnetic_sum[2], n[0])),
        2.0);
    target_current[2] = complex_scale_double(
        complex_subtract(complex_scale(magnetic_sum[1], n[0]),
                         complex_scale(magnetic_sum[0], n[1])),
        2.0);
  }
  const long long vector_count = target_count * 3;
  for (int component = 0; component < 3; ++component) {
    const long long index = target_index + target_count * component;
    store_expansion(electric[component], index, vector_count, electric_real,
                    electric_imag, electric_components_real,
                    electric_components_imag);
    store_expansion(magnetic_sum[component], index, vector_count,
                    magnetic_real, magnetic_imag,
                    magnetic_components_real, magnetic_components_imag);
    store_expansion(target_current[component], index, vector_count,
                    current_out_real, current_out_imag,
                    current_components_out_real,
                    current_components_out_imag);
  }
}

template <class T> struct DeviceBuffer {
  T *data = nullptr;
  ~DeviceBuffer() {
    if (data != nullptr)
      cudaFree(data);
  }
  bool allocate(std::size_t count) {
    return cudaMalloc(reinterpret_cast<void **>(&data), count * sizeof(T)) ==
           cudaSuccess;
  }
};

void set_error(char *buffer, int length, const char *stage,
               cudaError_t status) {
  if (buffer == nullptr || length <= 0)
    return;
  std::snprintf(buffer, static_cast<std::size_t>(length), "%s: %s", stage,
                cudaGetErrorString(status));
}

} // namespace

DRD_EXPORT int green_cuda_precision_run(
    int precision, long long source_count, long long target_count,
    const double *source_xyz, const double *current_real,
    const double *current_imag, const double *source_components_real,
    const double *source_components_imag, const long long *source_exponent,
    const double *weight, const double *target_xyz, const double *normal,
    double frequency, double wave_number, double permeability,
    int calculate_electric, int calculate_magnetic, int calculate_current,
    double *electric_real, double *electric_imag, double *magnetic_real,
    double *magnetic_imag, double *current_out_real, double *current_out_imag,
    double *electric_components_real, double *electric_components_imag,
    double *magnetic_components_real, double *magnetic_components_imag,
    double *current_components_real, double *current_components_imag,
    long long *electric_exponent, long long *magnetic_exponent,
    long long *current_exponent, double *timings, char *error_message,
    int error_length) {
  if (source_count < 1 || target_count < 1 || source_xyz == nullptr ||
      current_real == nullptr || current_imag == nullptr || weight == nullptr ||
      target_xyz == nullptr || normal == nullptr || electric_real == nullptr ||
      electric_imag == nullptr || magnetic_real == nullptr ||
      magnetic_imag == nullptr || current_out_real == nullptr ||
      current_out_imag == nullptr || electric_components_real == nullptr ||
      electric_components_imag == nullptr ||
      magnetic_components_real == nullptr ||
      magnetic_components_imag == nullptr ||
      current_components_real == nullptr ||
      current_components_imag == nullptr || electric_exponent == nullptr ||
      magnetic_exponent == nullptr || current_exponent == nullptr)
    return 1;
  if (precision != 1 && precision != 2 && precision != 4)
    return 2;
  const bool has_source_precision = source_components_real != nullptr ||
                                    source_components_imag != nullptr ||
                                    source_exponent != nullptr;
  if (has_source_precision &&
      (source_components_real == nullptr || source_components_imag == nullptr ||
       source_exponent == nullptr))
    return 10;
  cudaError_t status = cudaSetDevice(0);
  if (status != cudaSuccess) {
    set_error(error_message, error_length, "cudaSetDevice", status);
    return 3;
  }
  const std::size_t source_size = static_cast<std::size_t>(source_count);
  const std::size_t target_size = static_cast<std::size_t>(target_count);
  const std::size_t source_vector_size = source_size * 3;
  const std::size_t output_vector_size = target_size * 3;
  DeviceBuffer<double> device_source_xyz, device_current_real;
  DeviceBuffer<double> device_current_imag, device_weight;
  DeviceBuffer<double> device_source_components_real;
  DeviceBuffer<double> device_source_components_imag;
  DeviceBuffer<long long> device_source_exponent;
  DeviceBuffer<double> device_target_xyz, device_normal;
  DeviceBuffer<double> device_electric_real, device_electric_imag;
  DeviceBuffer<double> device_magnetic_real, device_magnetic_imag;
  DeviceBuffer<double> device_current_out_real, device_current_out_imag;
  DeviceBuffer<double> device_electric_components_real;
  DeviceBuffer<double> device_electric_components_imag;
  DeviceBuffer<double> device_magnetic_components_real;
  DeviceBuffer<double> device_magnetic_components_imag;
  DeviceBuffer<double> device_current_components_real;
  DeviceBuffer<double> device_current_components_imag;
  DeviceBuffer<long long> device_electric_exponent;
  DeviceBuffer<long long> device_magnetic_exponent;
  DeviceBuffer<long long> device_current_exponent;
  DeviceBuffer<int> device_coincident;
  if (!device_source_xyz.allocate(source_vector_size) ||
      !device_current_real.allocate(source_vector_size) ||
      !device_current_imag.allocate(source_vector_size) ||
      !device_weight.allocate(source_size) ||
      !device_target_xyz.allocate(output_vector_size) ||
      !device_normal.allocate(output_vector_size) ||
      !device_electric_real.allocate(output_vector_size) ||
      !device_electric_imag.allocate(output_vector_size) ||
      !device_magnetic_real.allocate(output_vector_size) ||
      !device_magnetic_imag.allocate(output_vector_size) ||
      !device_current_out_real.allocate(output_vector_size) ||
      !device_current_out_imag.allocate(output_vector_size) ||
      !device_electric_components_real.allocate(4 * output_vector_size) ||
      !device_electric_components_imag.allocate(4 * output_vector_size) ||
      !device_magnetic_components_real.allocate(4 * output_vector_size) ||
      !device_magnetic_components_imag.allocate(4 * output_vector_size) ||
      !device_current_components_real.allocate(4 * output_vector_size) ||
      !device_current_components_imag.allocate(4 * output_vector_size) ||
      !device_electric_exponent.allocate(output_vector_size) ||
      !device_magnetic_exponent.allocate(output_vector_size) ||
      !device_current_exponent.allocate(output_vector_size) ||
      !device_coincident.allocate(1)) {
    set_error(error_message, error_length, "cudaMalloc", cudaGetLastError());
    return 4;
  }
  const std::size_t source_component_size =
      source_vector_size * static_cast<std::size_t>(precision == 1 ? 1 : precision);
  if (has_source_precision &&
      (!device_source_components_real.allocate(source_component_size) ||
       !device_source_components_imag.allocate(source_component_size) ||
       !device_source_exponent.allocate(source_vector_size))) {
    set_error(error_message, error_length, "cudaMalloc source precision",
              cudaGetLastError());
    return 4;
  }
#define COPY_TO_DEVICE(destination, source, count)                              \
  if (status == cudaSuccess)                                                    \
    status = cudaMemcpy((destination), (source), (count) * sizeof(double),      \
                        cudaMemcpyHostToDevice)
  COPY_TO_DEVICE(device_source_xyz.data, source_xyz, source_vector_size);
  COPY_TO_DEVICE(device_current_real.data, current_real, source_vector_size);
  COPY_TO_DEVICE(device_current_imag.data, current_imag, source_vector_size);
  COPY_TO_DEVICE(device_weight.data, weight, source_size);
  COPY_TO_DEVICE(device_target_xyz.data, target_xyz, output_vector_size);
  COPY_TO_DEVICE(device_normal.data, normal, output_vector_size);
#undef COPY_TO_DEVICE
  if (status == cudaSuccess && has_source_precision)
    status = cudaMemcpy(device_source_components_real.data,
                        source_components_real,
                        source_component_size * sizeof(double),
                        cudaMemcpyHostToDevice);
  if (status == cudaSuccess && has_source_precision)
    status = cudaMemcpy(device_source_components_imag.data,
                        source_components_imag,
                        source_component_size * sizeof(double),
                        cudaMemcpyHostToDevice);
  if (status == cudaSuccess && has_source_precision)
    status = cudaMemcpy(device_source_exponent.data, source_exponent,
                        source_vector_size * sizeof(long long),
                        cudaMemcpyHostToDevice);
  if (status != cudaSuccess) {
    set_error(error_message, error_length, "cudaMemcpy host to device", status);
    return 5;
  }
  cudaMemset(device_electric_components_real.data, 0,
             4 * output_vector_size * sizeof(double));
  cudaMemset(device_electric_components_imag.data, 0,
             4 * output_vector_size * sizeof(double));
  cudaMemset(device_magnetic_components_real.data, 0,
             4 * output_vector_size * sizeof(double));
  cudaMemset(device_magnetic_components_imag.data, 0,
             4 * output_vector_size * sizeof(double));
  cudaMemset(device_current_components_real.data, 0,
             4 * output_vector_size * sizeof(double));
  cudaMemset(device_current_components_imag.data, 0,
             4 * output_vector_size * sizeof(double));
  cudaMemset(device_electric_exponent.data, 0,
             output_vector_size * sizeof(long long));
  cudaMemset(device_magnetic_exponent.data, 0,
             output_vector_size * sizeof(long long));
  cudaMemset(device_current_exponent.data, 0,
             output_vector_size * sizeof(long long));
  cudaMemset(device_coincident.data, 0, sizeof(int));

  cudaEvent_t begin = nullptr;
  cudaEvent_t end = nullptr;
  cudaEventCreate(&begin);
  cudaEventCreate(&end);
  cudaEventRecord(begin);
  const int threads = 128;
  const int blocks = static_cast<int>((target_count + threads - 1) / threads);
  if (precision == 1) {
    green_scaled_kernel<<<blocks, threads>>>(
        device_source_xyz.data, device_current_real.data,
        device_current_imag.data,
        has_source_precision ? device_source_components_real.data : nullptr,
        has_source_precision ? device_source_components_imag.data : nullptr,
        has_source_precision ? device_source_exponent.data : nullptr,
        device_weight.data, device_target_xyz.data, device_normal.data,
        source_count, target_count, frequency, wave_number, permeability,
        calculate_electric != 0, calculate_magnetic != 0,
        calculate_current != 0, device_electric_real.data,
        device_electric_imag.data, device_magnetic_real.data,
        device_magnetic_imag.data, device_current_out_real.data,
        device_current_out_imag.data, device_electric_components_real.data,
        device_electric_components_imag.data,
        device_magnetic_components_real.data,
        device_magnetic_components_imag.data,
        device_current_components_real.data,
        device_current_components_imag.data, device_electric_exponent.data,
        device_magnetic_exponent.data, device_current_exponent.data,
        device_coincident.data);
  } else if (precision == 2) {
    green_expansion_kernel<2><<<blocks, threads>>>(
        device_source_xyz.data, device_current_real.data,
        device_current_imag.data,
        has_source_precision ? device_source_components_real.data : nullptr,
        has_source_precision ? device_source_components_imag.data : nullptr,
        device_weight.data, device_target_xyz.data, device_normal.data,
        source_count, target_count, frequency, wave_number, permeability,
        calculate_electric != 0, calculate_magnetic != 0,
        calculate_current != 0, device_electric_real.data,
        device_electric_imag.data, device_magnetic_real.data,
        device_magnetic_imag.data, device_current_out_real.data,
        device_current_out_imag.data, device_electric_components_real.data,
        device_electric_components_imag.data,
        device_magnetic_components_real.data,
        device_magnetic_components_imag.data,
        device_current_components_real.data,
        device_current_components_imag.data, device_coincident.data);
  } else {
    green_expansion_kernel<4><<<blocks, threads>>>(
        device_source_xyz.data, device_current_real.data,
        device_current_imag.data,
        has_source_precision ? device_source_components_real.data : nullptr,
        has_source_precision ? device_source_components_imag.data : nullptr,
        device_weight.data, device_target_xyz.data, device_normal.data,
        source_count, target_count, frequency, wave_number, permeability,
        calculate_electric != 0, calculate_magnetic != 0,
        calculate_current != 0, device_electric_real.data,
        device_electric_imag.data, device_magnetic_real.data,
        device_magnetic_imag.data, device_current_out_real.data,
        device_current_out_imag.data, device_electric_components_real.data,
        device_electric_components_imag.data,
        device_magnetic_components_real.data,
        device_magnetic_components_imag.data,
        device_current_components_real.data,
        device_current_components_imag.data, device_coincident.data);
  }
  status = cudaGetLastError();
  if (status == cudaSuccess)
    status = cudaEventRecord(end);
  if (status == cudaSuccess)
    status = cudaEventSynchronize(end);
  float milliseconds = 0.0f;
  if (status == cudaSuccess)
    status = cudaEventElapsedTime(&milliseconds, begin, end);
  cudaEventDestroy(begin);
  cudaEventDestroy(end);
  if (status != cudaSuccess) {
    set_error(error_message, error_length, "CUDA Green kernel", status);
    return 6;
  }
  int coincident = 0;
  status = cudaMemcpy(&coincident, device_coincident.data, sizeof(int),
                      cudaMemcpyDeviceToHost);
  if (status != cudaSuccess) {
    set_error(error_message, error_length, "coincident flag copy", status);
    return 7;
  }
  if (coincident != 0)
    return 8;
#define COPY_TO_HOST(destination, source, count, type)                          \
  if (status == cudaSuccess)                                                    \
    status = cudaMemcpy((destination), (source), (count) * sizeof(type),        \
                        cudaMemcpyDeviceToHost)
  COPY_TO_HOST(electric_real, device_electric_real.data, output_vector_size,
               double);
  COPY_TO_HOST(electric_imag, device_electric_imag.data, output_vector_size,
               double);
  COPY_TO_HOST(magnetic_real, device_magnetic_real.data, output_vector_size,
               double);
  COPY_TO_HOST(magnetic_imag, device_magnetic_imag.data, output_vector_size,
               double);
  COPY_TO_HOST(current_out_real, device_current_out_real.data,
               output_vector_size, double);
  COPY_TO_HOST(current_out_imag, device_current_out_imag.data,
               output_vector_size, double);
  COPY_TO_HOST(electric_components_real,
               device_electric_components_real.data, 4 * output_vector_size,
               double);
  COPY_TO_HOST(electric_components_imag,
               device_electric_components_imag.data, 4 * output_vector_size,
               double);
  COPY_TO_HOST(magnetic_components_real,
               device_magnetic_components_real.data, 4 * output_vector_size,
               double);
  COPY_TO_HOST(magnetic_components_imag,
               device_magnetic_components_imag.data, 4 * output_vector_size,
               double);
  COPY_TO_HOST(current_components_real,
               device_current_components_real.data, 4 * output_vector_size,
               double);
  COPY_TO_HOST(current_components_imag,
               device_current_components_imag.data, 4 * output_vector_size,
               double);
  COPY_TO_HOST(electric_exponent, device_electric_exponent.data,
               output_vector_size, long long);
  COPY_TO_HOST(magnetic_exponent, device_magnetic_exponent.data,
               output_vector_size, long long);
  COPY_TO_HOST(current_exponent, device_current_exponent.data,
               output_vector_size, long long);
#undef COPY_TO_HOST
  if (status != cudaSuccess) {
    set_error(error_message, error_length, "cudaMemcpy device to host", status);
    return 9;
  }
  if (timings != nullptr) {
    timings[0] = static_cast<double>(milliseconds) * 1e-3;
    timings[1] = static_cast<double>(source_count);
    timings[2] = static_cast<double>(target_count);
  }
  return 0;
}

#include "../+backends/+cuda/+fp64_compat/+po_cuda/po_green_kernels.cu"
#include "../+backends/+cuda/green_modal_cuda_driver.cuh"
