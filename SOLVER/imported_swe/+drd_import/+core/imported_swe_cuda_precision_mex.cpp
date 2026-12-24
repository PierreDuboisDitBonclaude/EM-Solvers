#include "mex.h"

#include <cstdint>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

using RunCuda = int (*)(int, int, int, int, int, int, const double *,
    const double *, const double *, const double *, const double *,
    const double *, const double *, const double *, const double *,
    double, double, double, const double *, double *, double *, double *, long long *,
    double *, long long *, double *, long long *, double *, long long *,
    double *, double *,long long *, char *, int);

#ifdef _WIN32
static HMODULE library = nullptr;
#else
static void *library = nullptr;
#endif
static RunCuda run_cuda = nullptr;

namespace {
void load_backend(const char *path) {
  if (library != nullptr) return;
#ifdef _WIN32
  library = LoadLibraryA(path);
  if (library != nullptr)
    run_cuda = reinterpret_cast<RunCuda>(GetProcAddress(
        library, "imported_swe_cuda_precision_transport_v4"));
#else
  library = dlopen(path, RTLD_NOW);
  if (library != nullptr)
    run_cuda = reinterpret_cast<RunCuda>(dlsym(
        library, "imported_swe_cuda_precision_transport_v4"));
#endif
  if (library != nullptr) mexLock();
}

mxArray *complex_array(const mwSize *dimensions, mwSize count) {
  return mxCreateNumericArray(count, dimensions, mxDOUBLE_CLASS, mxCOMPLEX);
}

mxArray *limb_array(mwSize rows, mwSize columns, mwSize limbs) {
  const mwSize dimensions[3] = {rows, columns, limbs};
  return mxCreateNumericArray(3, dimensions, mxDOUBLE_CLASS, mxREAL);
}

mxArray *exponent_array(mwSize rows, mwSize columns, mwSize limbs) {
  const mwSize dimensions[3] = {rows, columns, limbs};
  return mxCreateNumericArray(3, dimensions, mxINT64_CLASS, mxREAL);
}

const double *imaginary_data(const mxArray *value,
                             std::vector<double> &zeros) {
  const double *result = mxGetPi(value);
  return result == nullptr ? zeros.data() : result;
}
}  // namespace

void mexFunction(int nlhs, mxArray *plhs[], int nrhs,
                 const mxArray *prhs[]) {
  if (nrhs != 14 || nlhs != 12)
    mexErrMsgIdAndTxt("solver2:imported_swe_cuda:usage",
                     "Invalid CUDA full-sphere analysis call.");
  char *path = mxArrayToString(prhs[0]);
  if (path == nullptr)
    mexErrMsgIdAndTxt("solver2:imported_swe_cuda:path",
                     "Invalid CUDA library path.");
  load_backend(path);
  mxFree(path);
  if (library == nullptr || run_cuda == nullptr)
    mexErrMsgIdAndTxt("solver2:imported_swe_cuda:load",
                     "Could not load the solver-local CUDA backend.");

  const int N = static_cast<int>(mxGetScalar(prhs[1]));
  const mwSize theta_count = mxGetNumberOfElements(prhs[2]);
  const mwSize phi_count = mxGetNumberOfElements(prhs[4]);
  const mwSize sample_count = theta_count * phi_count;
  const int maximum_m = static_cast<int>(mxGetScalar(prhs[11]));
  const int precision = static_cast<int>(mxGetScalar(prhs[12]));
  const mwSize mode_count = static_cast<mwSize>(2 * maximum_m + 1);
  if (N < 1 || theta_count < 2 || phi_count < 1 || maximum_m < 0 ||
      maximum_m > N || mxGetNumberOfElements(prhs[3]) != theta_count ||
      mxGetNumberOfElements(prhs[5]) != sample_count * (2*precision + 2) ||
      mxGetNumberOfElements(prhs[6]) != sample_count * (2*precision + 2) ||
      mxGetNumberOfElements(prhs[7]) != sample_count * (2*precision + 2) ||
      !mxIsDouble(prhs[13]) || mxIsComplex(prhs[13]) ||
      mxGetNumberOfElements(prhs[13]) != (16+theta_count+phi_count)*2*precision ||
      (precision != 1 && precision != 2 && precision != 4))
    mexErrMsgIdAndTxt("solver2:imported_swe_cuda:size",
                     "Input arrays or precision are inconsistent.");

  const mwSize q_dimensions[3] = {2, static_cast<mwSize>(2 * N + 1),
                                  static_cast<mwSize>(N)};
  plhs[0] = complex_array(q_dimensions, 3);
  plhs[1] = limb_array(mode_count, N, precision);
  plhs[2] = exponent_array(mode_count, N, precision);
  plhs[3] = limb_array(mode_count, N, precision);
  plhs[4] = exponent_array(mode_count, N, precision);
  plhs[5] = limb_array(mode_count, N, precision);
  plhs[6] = exponent_array(mode_count, N, precision);
  plhs[7] = limb_array(mode_count, N, precision);
  plhs[8] = exponent_array(mode_count, N, precision);
  plhs[9] = mxCreateDoubleMatrix(1, 1, mxREAL);

  plhs[10]=limb_array(8,1,precision);
  plhs[11]=exponent_array(8,1,precision);
  std::vector<double> zeros(sample_count * (2*precision + 2), 0.0);
  const double radius = mxGetScalar(prhs[8]);
  char error[1024] = {0};
  const int status = run_cuda(precision, N, static_cast<int>(theta_count),
      static_cast<int>(phi_count), maximum_m, mxIsInf(radius) ? 1 : 0,
      mxGetPr(prhs[2]), mxGetPr(prhs[3]), mxGetPr(prhs[4]),
      mxGetPr(prhs[5]), imaginary_data(prhs[5], zeros),
      mxGetPr(prhs[6]), imaginary_data(prhs[6], zeros),
      mxGetPr(prhs[7]), imaginary_data(prhs[7], zeros), radius,
      mxGetScalar(prhs[9]), mxGetScalar(prhs[10]), mxGetPr(prhs[13]),
      mxGetPr(plhs[0]), mxGetPi(plhs[0]), mxGetPr(plhs[1]),
      static_cast<long long *>(mxGetData(plhs[2])), mxGetPr(plhs[3]),
      static_cast<long long *>(mxGetData(plhs[4])), mxGetPr(plhs[5]),
      static_cast<long long *>(mxGetData(plhs[6])), mxGetPr(plhs[7]),
      static_cast<long long *>(mxGetData(plhs[8])), mxGetPr(plhs[9]),
      mxGetPr(plhs[10]),static_cast<long long *>(mxGetData(plhs[11])),
      error, static_cast<int>(sizeof(error)));
  if (status != 0)
    mexErrMsgIdAndTxt("solver2:imported_swe_cuda:runtime",
                     "CUDA backend failed (%d): %s", status, error);
}
