#pragma once
#include "../../+core/green_precision_transport.hpp"
// Plain C ABI shared by the MATLAB/Octave bridge and the CUDA library.
// Bump the entry-point version whenever this cross-compiler layout changes.
constexpr const char* green_modal_cuda_entry="green_modal_cuda_run_v2";
constexpr const char* green_modal_cuda_spectrum_entry="green_modal_cuda_spectrum_v1";
struct GreenModalCudaArgs {
  int limbs, ns, nt, source_rings, target_rings, mode_count, kernel_count;
  int calculate_e, calculate_h, calculate_j;
  const double *sx, *jr, *ji, *weight, *tx, *normal, *origin, *rotation;
  const double *jrc, *jic, *jre, *jie;
  int input_limbs;
  const int *source_ring, *target_ring, *modes, *kernel_ring, *kernel_azimuth, *kernel_sizes;
  double frequency, wave_number, permeability, mode_tolerance;
  int automatic_modes, resample, direct;
  drd_green_transport::Input current;
  drd_green_transport::Parameters parameters;
  double *visible[6], *parts[6], *exponents[6];
  int *selected;
  double *timing;
  const double *target_weight;
  double geometry_tolerance;
};
using GreenModalCudaRun = int (*)(const GreenModalCudaArgs *, char *, int);
