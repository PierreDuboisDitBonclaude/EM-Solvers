#include "mex.h"

#include <cstdint>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

using GreenCuda = int (*)(
    int, long long, long long, const double *, const double *, const double *,
    const double *, const double *, const long long *, const double *,
    const double *, const double *, double, double, double, int, int, int,
    double *, double *, double *, double *, double *, double *, double *,
    double *, double *, double *, double *, double *, long long *, long long *,
    long long *, double *, char *, int);

#ifdef _WIN32
static HMODULE library = nullptr;
#else
static void *library = nullptr;
#endif
static GreenCuda run_cuda = nullptr;

namespace {
void load_backend(const char *path) {
  if (library != nullptr)
    return;
#ifdef _WIN32
  library = LoadLibraryA(path);
  if (library != nullptr)
    run_cuda = reinterpret_cast<GreenCuda>(
        GetProcAddress(library, "green_cuda_precision_run"));
#else
  library = dlopen(path, RTLD_NOW);
  if (library != nullptr)
    run_cuda = reinterpret_cast<GreenCuda>(
        dlsym(library, "green_cuda_precision_run"));
#endif
  if (library != nullptr)
    mexLock();
}

mxArray *complex_matrix(mwSize rows) {
  return mxCreateDoubleMatrix(rows, 3, mxCOMPLEX);
}

mxArray *component_matrix(mwSize rows) {
  return mxCreateDoubleMatrix(rows, 12, mxREAL);
}

mxArray *exponent_matrix(mwSize rows) {
  return mxCreateNumericMatrix(rows, 3, mxINT64_CLASS, mxREAL);
}
} // namespace

void mexFunction(int nlhs, mxArray *plhs[], int nrhs,
                 const mxArray *prhs[]) {
  if ((nrhs != 13 && nrhs != 16) || nlhs != 13)
    mexErrMsgIdAndTxt("solver2:green_cuda:usage",
                      "Invalid CUDA Green call.");
  char *path = mxArrayToString(prhs[0]);
  if (path == nullptr)
    mexErrMsgIdAndTxt("solver2:green_cuda:path",
                     "Invalid CUDA library path.");
  load_backend(path);
  mxFree(path);
  if (library == nullptr)
    mexErrMsgIdAndTxt("solver2:green_cuda:load",
                     "Could not load the solver-local CUDA library.");
  if (run_cuda == nullptr)
    mexErrMsgIdAndTxt("solver2:green_cuda:symbol",
                     "CUDA Green entry point is missing.");

  const mwSize source_count = mxGetM(prhs[1]);
  const mwSize target_count = mxGetM(prhs[4]);
  if (source_count < 1 || target_count < 1 || mxGetN(prhs[1]) != 3 ||
      mxGetM(prhs[2]) != source_count || mxGetN(prhs[2]) != 3 ||
      mxGetNumberOfElements(prhs[3]) != source_count ||
      mxGetN(prhs[4]) != 3 || mxGetM(prhs[5]) != target_count ||
      mxGetN(prhs[5]) != 3)
    mexErrMsgIdAndTxt("solver2:green_cuda:size",
                      "Input array sizes are inconsistent.");

  const int precision = static_cast<int>(mxGetScalar(prhs[12]));
  const double *source_components_real = nullptr;
  const double *source_components_imag = nullptr;
  const long long *source_exponent = nullptr;
  if (nrhs == 16) {
    const mwSize vector_count = source_count * 3;
    const mwSize component_count =
        precision == 1 ? vector_count : vector_count * precision;
    if (!mxIsDouble(prhs[13]) || mxIsComplex(prhs[13]) ||
        !mxIsDouble(prhs[14]) || mxIsComplex(prhs[14]) ||
        !mxIsInt64(prhs[15]) ||
        mxGetNumberOfElements(prhs[13]) != component_count ||
        mxGetNumberOfElements(prhs[14]) != component_count ||
        mxGetNumberOfElements(prhs[15]) != vector_count)
      mexErrMsgIdAndTxt("solver2:green_cuda:precisionInput",
                        "Source precision arrays are inconsistent.");
    source_components_real = mxGetPr(prhs[13]);
    source_components_imag = mxGetPr(prhs[14]);
    source_exponent =
        static_cast<const long long *>(mxGetData(prhs[15]));
  }

  std::vector<double> zero_current(source_count * 3, 0.0);
  const double *current_imag = mxGetPi(prhs[2]);
  if (current_imag == nullptr)
    current_imag = zero_current.data();

  for (int index = 0; index < 3; ++index)
    plhs[index] = complex_matrix(target_count);
  for (int index = 3; index < 9; ++index)
    plhs[index] = component_matrix(target_count);
  for (int index = 9; index < 12; ++index)
    plhs[index] = exponent_matrix(target_count);
  plhs[12] = mxCreateDoubleMatrix(1, 3, mxREAL);

  char error[1024] = {0};
  const int status = run_cuda(
      precision,
      static_cast<long long>(source_count),
      static_cast<long long>(target_count), mxGetPr(prhs[1]),
      mxGetPr(prhs[2]), current_imag, source_components_real,
      source_components_imag, source_exponent, mxGetPr(prhs[3]),
      mxGetPr(prhs[4]), mxGetPr(prhs[5]), mxGetScalar(prhs[6]),
      mxGetScalar(prhs[7]), mxGetScalar(prhs[8]),
      mxIsLogicalScalarTrue(prhs[9]) ? 1 : 0,
      mxIsLogicalScalarTrue(prhs[10]) ? 1 : 0,
      mxIsLogicalScalarTrue(prhs[11]) ? 1 : 0, mxGetPr(plhs[0]),
      mxGetPi(plhs[0]), mxGetPr(plhs[1]), mxGetPi(plhs[1]),
      mxGetPr(plhs[2]), mxGetPi(plhs[2]), mxGetPr(plhs[3]),
      mxGetPr(plhs[4]), mxGetPr(plhs[5]), mxGetPr(plhs[6]),
      mxGetPr(plhs[7]), mxGetPr(plhs[8]),
      static_cast<long long *>(mxGetData(plhs[9])),
      static_cast<long long *>(mxGetData(plhs[10])),
      static_cast<long long *>(mxGetData(plhs[11])), mxGetPr(plhs[12]),
      error, static_cast<int>(sizeof(error)));
  if (status == 8)
    mexErrMsgIdAndTxt("green_surface_transfer:CoincidentPoints",
                     "Source and target points must not coincide.");
  if (status != 0)
    mexErrMsgIdAndTxt("solver2:green_cuda:runtime",
                     "CUDA backend failed (%d): %s", status, error);
}
