#include "mex.h"

#include <cstdint>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

using GaussianCuda = int (*)(
    int, long long, const double *, const double *, const double *, double,
    double, int, int, double, double, double, const double *, const double *,
    const double *, long long, int, double *, double *, double *, double *,
    double *, double *, double *, double *, double *, double *, double *,
    double *, long long *, long long *, long long *, double *, long long *,
    double *, double *, char *, int);

#ifdef _WIN32
static HMODULE library = nullptr;
#else
static void *library = nullptr;
#endif
static GaussianCuda run_cuda = nullptr;

namespace {
void load_backend(const char *path) {
  if (library != nullptr)
    return;
#ifdef _WIN32
  library = LoadLibraryA(path);
  if (library != nullptr)
    run_cuda = reinterpret_cast<GaussianCuda>(
        GetProcAddress(library, "gaussian_cuda_precision_run"));
#else
  library = dlopen(path, RTLD_NOW);
  if (library != nullptr)
    run_cuda = reinterpret_cast<GaussianCuda>(
        dlsym(library, "gaussian_cuda_precision_run"));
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
  if (nrhs != 16 || nlhs != 16)
    mexErrMsgIdAndTxt("solver2:gaussian_cuda:usage",
                     "Invalid CUDA Gaussian call.");
  char *path = mxArrayToString(prhs[0]);
  if (path == nullptr)
    mexErrMsgIdAndTxt("solver2:gaussian_cuda:path",
                     "Invalid CUDA library path.");
  load_backend(path);
  mxFree(path);
  if (library == nullptr)
    mexErrMsgIdAndTxt("solver2:gaussian_cuda:load",
                     "Could not load the solver-local CUDA library.");
  if (run_cuda == nullptr)
    mexErrMsgIdAndTxt("solver2:gaussian_cuda:symbol",
                     "CUDA Gaussian entry point is missing.");

  const mwSize point_count = mxGetM(prhs[1]);
  const mwSize quadrature_count = mxGetNumberOfElements(prhs[12]);
  if (point_count < 1 || mxGetN(prhs[1]) != 3 ||
      mxGetNumberOfElements(prhs[2]) != 3 ||
      mxGetM(prhs[3]) != 3 || mxGetN(prhs[3]) != 3 ||
      mxGetM(prhs[11]) != point_count || mxGetN(prhs[11]) != 3 ||
      quadrature_count < 1 ||
      mxGetNumberOfElements(prhs[13]) != quadrature_count)
    mexErrMsgIdAndTxt("solver2:gaussian_cuda:size",
                     "Input array sizes are inconsistent.");

  for (int index = 0; index < 3; ++index)
    plhs[index] = complex_matrix(point_count);
  for (int index = 3; index < 9; ++index)
    plhs[index] = component_matrix(point_count);
  for (int index = 9; index < 12; ++index)
    plhs[index] = exponent_matrix(point_count);
  plhs[12] = mxCreateDoubleMatrix(3, 4, mxREAL);
  plhs[13] = mxCreateNumericMatrix(1, 3, mxINT64_CLASS, mxREAL);
  plhs[14] = mxCreateDoubleMatrix(1, 3, mxREAL);
  plhs[15] = mxCreateDoubleMatrix(1, 2, mxREAL);

  char error[1024] = {0};
  const int status = run_cuda(
      static_cast<int>(mxGetScalar(prhs[15])),
      static_cast<long long>(point_count), mxGetPr(prhs[1]),
      mxGetPr(prhs[2]), mxGetPr(prhs[3]), mxGetScalar(prhs[4]),
      mxGetScalar(prhs[5]), static_cast<int>(mxGetScalar(prhs[6])),
      mxIsLogicalScalarTrue(prhs[7]) ? 1 : 0, mxGetScalar(prhs[8]),
      mxGetScalar(prhs[9]), mxGetScalar(prhs[10]), mxGetPr(prhs[11]),
      mxGetPr(prhs[12]), mxGetPr(prhs[13]),
      static_cast<long long>(quadrature_count),
      mxIsLogicalScalarTrue(prhs[14]) ? 1 : 0, mxGetPr(plhs[0]),
      mxGetPi(plhs[0]), mxGetPr(plhs[1]), mxGetPi(plhs[1]),
      mxGetPr(plhs[2]), mxGetPi(plhs[2]), mxGetPr(plhs[3]),
      mxGetPr(plhs[4]), mxGetPr(plhs[5]), mxGetPr(plhs[6]),
      mxGetPr(plhs[7]), mxGetPr(plhs[8]),
      static_cast<long long *>(mxGetData(plhs[9])),
      static_cast<long long *>(mxGetData(plhs[10])),
      static_cast<long long *>(mxGetData(plhs[11])), mxGetPr(plhs[12]),
      static_cast<long long *>(mxGetData(plhs[13])), mxGetPr(plhs[14]),
      mxGetPr(plhs[15]), error, static_cast<int>(sizeof(error)));
  if (status == 8)
    mexErrMsgIdAndTxt("gaussian_source:Target",
                     "A target point lies at the feed origin.");
  if (status == 10)
    mexErrMsgIdAndTxt("gaussian_source:Target",
                     "Target normals must be nonzero.");
  if (status != 0)
    mexErrMsgIdAndTxt("solver2:gaussian_cuda:runtime",
                     "CUDA backend failed (%d): %s", status, error);
}
