#include "../../../+core/field_combine_fp64_native_core.hpp"
#include "mex.h"

#include <vector>

#ifndef _OPENMP
#error This native compatibility adapter requires OpenMP build flags.
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
extern "C" __declspec(dllimport) decltype(omp_get_max_threads) omp_get_max_threads;
#endif

namespace {
void keep_openmp_runtime() {
#ifdef _WIN32
  // Pool threads can outlive this MEX; retain their actual runtime DLL.
  static const bool retained = []() {
    HMODULE runtime = nullptr;
    return GetModuleHandleExA(
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
        reinterpret_cast<LPCSTR>(&omp_get_max_threads), &runtime) != 0;
  }();
  if (!retained)
    mexErrMsgIdAndTxt("solver2:field_combine_fp64:openmp_runtime",
                     "Cannot retain the OpenMP runtime.");
#endif
}

void validate(const mxArray *value) {
  if (!mxIsDouble(value) || mxIsSparse(value))
    mexErrMsgIdAndTxt("solver2:field_combine_fp64:type",
                     "Inputs must be full double arrays.");
}

std::vector<mwSize> output_dimensions(const mxArray *values,
                                      std::size_t field_count) {
  const mwSize count = mxGetNumberOfDimensions(values);
  const mwSize *input = mxGetDimensions(values);
  std::vector<mwSize> output(input, input + count);
  if (!(count == 2 && field_count == 1)) {
    output.pop_back();
    if (output.empty())
      output.push_back(1);
    if (output.size() == 1)
      output.push_back(1);
  }
  return output;
}
} // namespace

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[]) {
  if (nrhs != 3 || nlhs < 1 || nlhs > 2)
    mexErrMsgIdAndTxt("solver2:field_combine_fp64:usage",
                     "Use value = field_combine_fp64_compat_mex(fields, coefficients, parallel).");
  validate(prhs[0]);
  validate(prhs[1]);
  keep_openmp_runtime();
  const mwSize dimension_count = mxGetNumberOfDimensions(prhs[0]);
  const mwSize *dimensions = mxGetDimensions(prhs[0]);
  const std::size_t field_count = dimensions[dimension_count - 1];
  if (mxGetNumberOfElements(prhs[1]) != field_count)
    mexErrMsgIdAndTxt("solver2:field_combine_fp64:size",
                     "Coefficient count must equal the last field dimension.");
  const std::size_t output_count =
      mxGetNumberOfElements(prhs[0]) / field_count;
  const std::vector<mwSize> shape = output_dimensions(prhs[0], field_count);
  plhs[0] = mxCreateNumericArray(static_cast<mwSize>(shape.size()),
                                 shape.data(), mxDOUBLE_CLASS, mxCOMPLEX);
  int threads_used = 1;
  drd_field_combine_fp64::combine_compat(
      mxGetPr(prhs[0]), mxGetPi(prhs[0]), mxGetPr(prhs[1]),
      mxGetPi(prhs[1]), output_count, field_count,
      mxIsLogicalScalarTrue(prhs[2]), mxGetPr(plhs[0]), mxGetPi(plhs[0]),
      nlhs == 2 ? &threads_used : nullptr);
  if (nlhs == 2)
    plhs[1] = mxCreateDoubleScalar(threads_used);
}
