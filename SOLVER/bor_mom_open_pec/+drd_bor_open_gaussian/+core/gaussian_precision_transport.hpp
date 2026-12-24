#pragma once
#include <cstddef>
namespace drd_gaussian_transport {
struct Input {
  const double *real=nullptr,*imag=nullptr,*real_exponent=nullptr,*imag_exponent=nullptr;
  int limbs=0;
  std::size_t real_exponent_stride=0,imag_exponent_stride=0;
};
struct Output {
  double *real=nullptr,*imag=nullptr,*real_exponent=nullptr,*imag_exponent=nullptr;
  int limbs=0;
};
}
