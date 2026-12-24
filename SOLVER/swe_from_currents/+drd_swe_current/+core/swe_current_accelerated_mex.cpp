#include "current_transport_mex.hpp"
#include "mex.h"
#include "swe_current_accelerated_wire.hpp"
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#ifdef DRD_CURRENT_CUDA
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include "swe_current_accelerated_native.hpp"
#endif

namespace {
std::string text(const mxArray *a) {
  char *p = mxArrayToString(a);
  if (!p)
    throw std::runtime_error("Expected text.");
  std::string s(p);
  mxFree(p);
  return s;
}
int integer(const mxArray *a, int lo, int hi) {
  if (!mxIsDouble(a) || mxIsComplex(a) || mxGetNumberOfElements(a) != 1)
    throw std::runtime_error("Expected scalar integer.");
  double x = mxGetScalar(a);
  if (!std::isfinite(x) || x != std::floor(x) || x < lo || x > hi)
    throw std::runtime_error("Integer outside supported range.");
  return int(x);
}
void set(mxArray *s, const char *key, mxArray *a) { mxSetField(s, 0, key, a); }
double *matrix(mxArray *s, const char *key, mwSize a, mwSize b) {
  auto v = mxCreateDoubleMatrix(a, b, mxREAL);
  set(s, key, v);
  return mxGetPr(v);
}
void payload(mxArray *s, const char *prefix, int limbs, mwSize m, mwSize n, double *&re,
             std::int64_t *&rex, double *&im, std::int64_t *&imx) {
  const mwSize dims[3] = {m, n, static_cast<mwSize>(limbs)};
  auto real = mxCreateNumericArray(3, dims, mxDOUBLE_CLASS, mxREAL),
       imag = mxCreateNumericArray(3, dims, mxDOUBLE_CLASS, mxREAL);
  auto real_exp = mxCreateNumericArray(3, dims, mxINT64_CLASS, mxREAL),
       imag_exp = mxCreateNumericArray(3, dims, mxINT64_CLASS, mxREAL);
  re = mxGetPr(real);
  im = mxGetPr(imag);
  rex = static_cast<std::int64_t *>(mxGetData(real_exp));
  imx = static_cast<std::int64_t *>(mxGetData(imag_exp));
  set(s, (std::string(prefix) + "rl").c_str(), real);
  set(s, (std::string(prefix) + "il").c_str(), imag);
  set(s, (std::string(prefix) + "re").c_str(), real_exp);
  set(s, (std::string(prefix) + "ie").c_str(), imag_exp);
}
} // namespace
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[]) {
  try {
    current_transport_keep_openmp_runtime();
    if (nlhs != 1 || nrhs != 9)
      throw std::runtime_error(
          "Expected action, wire, ring starts, m, N, limbs, ring batch, workers, library.");
    SWECurrentRequest r{};
    SWECurrentOutput o{};
    r.action = integer(prhs[0], 0, 2);
    r.N = integer(prhs[4], 1, 1000000);
    r.limbs = integer(prhs[5], 1, 4);
    if (r.limbs == 3)
      throw std::runtime_error("Only Scaled, DD and QD are supported.");
    r.ring_batch = integer(prhs[6], 8, 4096);
    r.workers = integer(prhs[7], 0, 1024);
    if (!mxIsDouble(prhs[1]) || mxIsComplex(prhs[1]) || mxGetNumberOfElements(prhs[1]) < 5)
      throw std::runtime_error("Invalid current transport.");
    r.wire = mxGetPr(prhs[1]);
    r.wire_count = mxGetNumberOfElements(prhs[1]);
    double ns = r.wire[0];
    if (!std::isfinite(ns) || ns < 1 || ns != std::floor(ns) || ns > 100000000)
      throw std::runtime_error("Invalid source count.");
    r.points = static_cast<std::size_t>(ns);
    current_transport_wire(prhs[1], r.points, 0);
    if (!mxIsInt64(prhs[2]) || mxIsComplex(prhs[2]) || mxGetNumberOfElements(prhs[2]) < 2)
      throw std::runtime_error("Invalid ring starts.");
    r.starts = static_cast<const std::int64_t *>(mxGetData(prhs[2]));
    r.rings = mxGetNumberOfElements(prhs[2]) - 1;
    if (r.starts[0] != 0 || r.starts[r.rings] != static_cast<std::int64_t>(r.points))
      throw std::runtime_error("Ring coverage mismatch.");
    for (std::size_t i = 0; i < r.rings; ++i)
      if (r.starts[i] >= r.starts[i + 1])
        throw std::runtime_error("Empty or unordered ring.");
    if (!mxIsDouble(prhs[3]) || mxIsComplex(prhs[3]))
      throw std::runtime_error("Invalid mode list.");
    r.m = mxGetPr(prhs[3]);
    r.modes = mxGetNumberOfElements(prhs[3]);
    if (r.action != 0 && r.modes == 0)
      throw std::runtime_error("Empty mode list.");
    for (std::size_t i = 0; i < r.modes; ++i)
      if (!std::isfinite(r.m[i]) || r.m[i] != std::floor(r.m[i]) || std::abs(r.m[i]) > r.N)
        throw std::runtime_error("Invalid m.");
    if (r.modes > std::numeric_limits<std::size_t>::max() / r.N / sizeof(double) / r.limbs / 16)
      throw std::runtime_error("Output size overflow.");
    const char *fields[] = {"geometry",
                            "shift",
                            "energy",
                            "q1r",
                            "q1i",
                            "q2r",
                            "q2i",
                            "q1rl",
                            "q1il",
                            "q1re",
                            "q1ie",
                            "q2rl",
                            "q2il",
                            "q2re",
                            "q2ie",
                            "seconds",
                            "preparation_seconds",
                            "spectrum_seconds",
                            "projection_seconds",
                            "workers_used",
                            "batch_used"};
    auto result = mxCreateStructMatrix(1, 1, 21, fields);
    plhs[0] = result;
    if (r.action == 0)
      o.geometry = matrix(result, "geometry", r.points, 3);
    if (r.action == 1)
      o.energy = matrix(result, "energy", r.modes, 1);
    if (r.action == 2) {
      o.q1r = matrix(result, "q1r", r.modes, r.N);
      o.q1i = matrix(result, "q1i", r.modes, r.N);
      o.q2r = matrix(result, "q2r", r.modes, r.N);
      o.q2i = matrix(result, "q2i", r.modes, r.N);
      payload(result, "q1", r.limbs, r.modes, r.N, o.q1rl, o.q1re, o.q1il, o.q1ie);
      payload(result, "q2", r.limbs, r.modes, r.N, o.q2rl, o.q2re, o.q2il, o.q2ie);
    }
#ifdef DRD_CURRENT_CUDA
    const auto path = text(prhs[8]);
    HMODULE library = LoadLibraryA(path.c_str());
    if (!library)
      throw std::runtime_error("Cannot load accelerated current CUDA library.");
    auto function = reinterpret_cast<SWECurrentAccelerated>(
        GetProcAddress(library, "swe_current_accelerated_v1"));
    if (!function) {
      FreeLibrary(library);
      throw std::runtime_error("Accelerated current CUDA ABI unavailable.");
    }
    char error[1024] = {};
    const int status = function(&r, &o, error, sizeof(error));
    FreeLibrary(library);
    if (status)
      throw std::runtime_error(error);
#else
    if (r.limbs == 1)
      drd_current_accelerated::run<double>(r, o);
    else if (r.limbs == 2)
      drd_current_accelerated::run<dd_real>(r, o);
    else
      drd_current_accelerated::run<qd_real>(r, o);
#endif
    set(result, "shift", mxCreateDoubleScalar(o.shift));
    set(result, "seconds", mxCreateDoubleScalar(o.seconds));
    set(result, "preparation_seconds", mxCreateDoubleScalar(o.preparation_seconds));
    set(result, "spectrum_seconds", mxCreateDoubleScalar(o.spectrum_seconds));
    set(result, "projection_seconds", mxCreateDoubleScalar(o.projection_seconds));
    set(result, "workers_used", mxCreateDoubleScalar(o.workers_used));
    set(result, "batch_used", mxCreateDoubleScalar(o.batch_used));
  } catch (const std::exception &e) {
    mexErrMsgIdAndTxt("swe_from_currents:Accelerated", "%s", e.what());
  }
}
