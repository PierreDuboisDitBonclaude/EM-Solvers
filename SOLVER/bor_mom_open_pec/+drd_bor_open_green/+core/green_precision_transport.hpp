#pragma once
#include <cstddef>

namespace drd_green_transport {
struct Input {
  const double *real = nullptr;
  const double *imag = nullptr;
  const double *real_exponent = nullptr;
  const double *imag_exponent = nullptr;
  int limbs = 0;
  std::size_t real_exponent_stride = 0;
  std::size_t imag_exponent_stride = 0;
};
struct Output {
  double *real = nullptr;
  double *imag = nullptr;
  double *real_exponent = nullptr;
  double *imag_exponent = nullptr;
  int limbs = 0;
};
struct Parameters {
  Input source_xyz, target_xyz, normal, source_weight, target_weight;
  Input origin, rotation, frequency, wave_number, permeability;
};
template<class Traits>
inline typename Traits::Real real(const Input& p,std::size_t i,std::size_t stride,double fallback) {
  return Traits::load(p.real,p.real_exponent,i,stride,p.limbs,fallback,p.real_exponent_stride);
}
}
