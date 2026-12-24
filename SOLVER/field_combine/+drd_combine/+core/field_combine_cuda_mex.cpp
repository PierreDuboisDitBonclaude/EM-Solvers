#include "mex.h"

#include <algorithm>
#include <cstdint>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

using FieldCombineCuda = int (*)(
    int, std::int64_t, int, const double *, const double *, const double *,
    const double *, double *, double *, double *, double *, std::int64_t *,
    double *, char *, int);

#ifdef _WIN32
static HMODULE library = nullptr;
#else
static void *library = nullptr;
#endif
static FieldCombineCuda run_cuda = nullptr;

namespace {
void load_backend(const char *path) {
  if (library != nullptr)
    return;
#ifdef _WIN32
  library = LoadLibraryA(path);
  if (library != nullptr)
    run_cuda = reinterpret_cast<FieldCombineCuda>(
        GetProcAddress(library, "field_combine_cuda_run"));
#else
  library = dlopen(path, RTLD_NOW);
  if (library != nullptr)
    run_cuda = reinterpret_cast<FieldCombineCuda>(
        dlsym(library, "field_combine_cuda_run"));
#endif
  if (library != nullptr)
    mexLock();
}

mxArray *complex_vector(mwSize rows) {
  return mxCreateDoubleMatrix(rows, 1, mxCOMPLEX);
}
} // namespace

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[]) {
  if (nrhs != 4 || nlhs != 5)
    mexErrMsgIdAndTxt("solver2:field_combine_cuda:usage",
                     "Inputs: library, values, coefficients, precision.");
  if (!mxIsDouble(prhs[1]) || mxIsSparse(prhs[1]) ||
      !mxIsDouble(prhs[2]) || mxIsSparse(prhs[2]))
    mexErrMsgIdAndTxt("solver2:field_combine_cuda:type",
                     "Values and coefficients must be full Double arrays.");
  char *path = mxArrayToString(prhs[0]);
  if (path == nullptr)
    mexErrMsgIdAndTxt("solver2:field_combine_cuda:path",
                     "Invalid CUDA library path.");
  load_backend(path);
  mxFree(path);
  if (library == nullptr)
    mexErrMsgIdAndTxt("solver2:field_combine_cuda:load",
                     "Could not load the solver-local CUDA library.");
  if (run_cuda == nullptr)
    mexErrMsgIdAndTxt("solver2:field_combine_cuda:symbol",
                     "CUDA field-combine entry point is missing.");

  const mwSize output_count = mxGetM(prhs[1]);
  const mwSize item_count = mxGetN(prhs[1]);
  if (output_count < 1 || item_count < 1 ||
      mxGetNumberOfElements(prhs[2]) != item_count)
    mexErrMsgIdAndTxt("solver2:field_combine_cuda:size",
                     "Values and coefficient sizes are inconsistent.");
  std::vector<double> zero_values(mxGetNumberOfElements(prhs[1]), 0.0);
  std::vector<double> zero_coefficients(item_count, 0.0);
  const double *value_imag = mxGetPi(prhs[1]);
  const double *coefficient_imag = mxGetPi(prhs[2]);
  if (value_imag == nullptr)
    value_imag = zero_values.data();
  if (coefficient_imag == nullptr)
    coefficient_imag = zero_coefficients.data();

  plhs[0] = complex_vector(output_count);
  plhs[1] = mxCreateDoubleMatrix(output_count, 4, mxREAL);
  plhs[2] = mxCreateDoubleMatrix(output_count, 4, mxREAL);
  plhs[3] = mxCreateNumericMatrix(output_count, 1, mxINT64_CLASS, mxREAL);
  plhs[4] = mxCreateDoubleMatrix(1, 3, mxREAL);
  char error[1024] = {0};
  const int status = run_cuda(
      static_cast<int>(mxGetScalar(prhs[3])),
      static_cast<std::int64_t>(output_count), static_cast<int>(item_count),
      mxGetPr(prhs[1]), value_imag, mxGetPr(prhs[2]), coefficient_imag,
      mxGetPr(plhs[0]), mxGetPi(plhs[0]), mxGetPr(plhs[1]),
      mxGetPr(plhs[2]), static_cast<std::int64_t *>(mxGetData(plhs[3])),
      mxGetPr(plhs[4]), error, static_cast<int>(sizeof(error)));
  if (status != 0)
    mexErrMsgIdAndTxt("solver2:field_combine_cuda:runtime",
                     "CUDA backend failed (%d): %s", status, error);
}
