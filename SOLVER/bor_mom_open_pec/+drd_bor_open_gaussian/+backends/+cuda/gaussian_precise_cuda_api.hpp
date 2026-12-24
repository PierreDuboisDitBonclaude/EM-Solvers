#pragma once
#include "../../+core/gaussian_precision_transport.hpp"
// Bump the entry-point version whenever this cross-compiler layout changes.
constexpr const char* gaussian_precise_cuda_entry="gaussian_precise_cuda_run_v2";
struct GaussianPreciseCudaArgs {
  int count,limbs,polarization,far_field,current,default_power;
  drd_gaussian_transport::Input parameter[9];
  double *visible[6],*parts[6],*exponents[6],*normalization,*power;
  double *scalar_parts[2],*scalar_exponents[2];
};
using GaussianPreciseCudaRun=int(*)(const GaussianPreciseCudaArgs*,char*,int);
