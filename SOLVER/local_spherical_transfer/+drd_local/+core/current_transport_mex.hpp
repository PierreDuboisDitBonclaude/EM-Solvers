#pragma once
#include "mex.h"
#include <cmath>

#if defined(_WIN32) && defined(_OPENMP)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <omp.h>
#ifdef _MSC_VER
// Resolve the imported runtime address, not an MSVC module-local thunk.
extern "C" __declspec(dllimport) decltype(omp_get_max_threads) omp_get_max_threads;
#endif
#endif

inline void current_transport_keep_openmp_runtime() {
#if defined(_WIN32) && defined(_OPENMP)
  // Pool threads outlive MEX unload; retain their runtime, not this MEX.
  static const bool retained=[]() {
    HMODULE runtime=nullptr;
    if (!GetModuleHandleExA(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
            reinterpret_cast<LPCSTR>(&omp_get_max_threads), &runtime))
      mexErrMsgIdAndTxt("current_transport:OpenMPLifetime",
                       "Cannot retain the OpenMP worker runtime.");
    return true;
  }();
  (void)retained;
#endif
}
inline const double *current_transport_wire(const mxArray *a,
                                             std::size_t ns,
                                             std::size_t nt) {
  if (!a) return nullptr;
  if (!mxIsDouble(a) || mxIsComplex(a) || mxIsSparse(a) ||
      mxGetNumberOfElements(a)<5)
    mexErrMsgIdAndTxt("current_transport:Wire","Invalid precision transport.");
  const double *w=mxGetPr(a);
  const std::size_t total=7*ns+3*nt+16;
  if (w[0]!=ns || w[1]!=nt || w[2]<1 || !std::isfinite(w[2]) ||
      w[2]!=std::floor(w[2]) || w[3]!=total ||
      (w[4]!=1 && w[4]!=-1) ||
      mxGetNumberOfElements(a)!=5+4*total*w[2])
    mexErrMsgIdAndTxt("current_transport:Wire","Inconsistent precision transport dimensions.");
  for (std::size_t i=5;i<mxGetNumberOfElements(a);++i)
    if (!std::isfinite(w[i]))
      mexErrMsgIdAndTxt("current_transport:Wire","Nonfinite precision component.");
  return w;
}
