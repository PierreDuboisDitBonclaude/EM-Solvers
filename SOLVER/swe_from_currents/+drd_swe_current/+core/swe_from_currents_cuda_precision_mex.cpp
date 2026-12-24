#include "mex.h"
#include "current_transport_mex.hpp"

#include <cstdint>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

using RunCuda = int (*)(int, int, long long, int, int, const double *,
    const double *, const double *, const double *, const long long *,
    const double *, const double *, double, double, double *, double *,
    double *, double *, double *, long long *, double *, long long *,
    double *, long long *, double *, long long *, double *, char *, int, const double *, long long);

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
        library, "swe_from_currents_cuda_transport_run"));
#else
  library = dlopen(path, RTLD_NOW);
  if (library != nullptr)
    run_cuda = reinterpret_cast<RunCuda>(dlsym(
        library, "swe_from_currents_cuda_transport_run"));
#endif
  if (library != nullptr) mexLock();
}

mxArray *complex_matrix(mwSize rows, mwSize columns) {
  return mxCreateDoubleMatrix(rows, columns, mxCOMPLEX);
}

mxArray *limb_array(mwSize rows, mwSize columns, mwSize limbs) {
  const mwSize dimensions[3] = {rows, columns, limbs};
  return mxCreateNumericArray(3, dimensions, mxDOUBLE_CLASS, mxREAL);
}

mxArray *exponent_array(mwSize rows, mwSize columns, mwSize limbs) {
  const mwSize dimensions[3] = {rows, columns, limbs};
  return mxCreateNumericArray(3, dimensions, mxINT64_CLASS, mxREAL);
}
}  // namespace

void mexFunction(int nlhs, mxArray *plhs[], int nrhs,
                 const mxArray *prhs[]) {
  if (nrhs != 12 || nlhs != 11)
    mexErrMsgIdAndTxt("solver2:swe_from_currents_cuda:usage",
                     "Invalid CUDA Hansen projection call.");
  char *path = mxArrayToString(prhs[0]);
  if (path == nullptr)
    mexErrMsgIdAndTxt("solver2:swe_from_currents_cuda:path",
                     "Invalid CUDA library path.");
  load_backend(path);
  mxFree(path);
  if (library == nullptr || run_cuda == nullptr)
    mexErrMsgIdAndTxt("solver2:swe_from_currents_cuda:load",
                     "Could not load the solver-local CUDA backend.");

  const int N = static_cast<int>(mxGetScalar(prhs[1]));
  const mwSize point_count = mxGetM(prhs[2]);
  const mwSize mode_count = mxGetNumberOfElements(prhs[7]);
  const mwSize ring_start_count = mxGetNumberOfElements(prhs[5]);
  const int precision = static_cast<int>(mxGetScalar(prhs[10]));
  if (N < 1 || point_count < 1 || mode_count < 1 || ring_start_count < 2 ||
      mxGetN(prhs[2]) != 3 || mxGetM(prhs[3]) != point_count ||
      mxGetN(prhs[3]) != 3 || mxGetNumberOfElements(prhs[4]) != point_count ||
      !mxIsInt64(prhs[5]) || mxGetNumberOfElements(prhs[6]) != 3 ||
      (precision != 1 && precision != 2 && precision != 4))
    mexErrMsgIdAndTxt("solver2:swe_from_currents_cuda:size",
                     "Input arrays or precision are inconsistent.");

  plhs[0] = complex_matrix(mode_count, N);
  plhs[1] = complex_matrix(mode_count, N);
  plhs[2] = limb_array(mode_count, N, precision);
  plhs[3] = exponent_array(mode_count, N, precision);
  plhs[4] = limb_array(mode_count, N, precision);
  plhs[5] = exponent_array(mode_count, N, precision);
  plhs[6] = limb_array(mode_count, N, precision);
  plhs[7] = exponent_array(mode_count, N, precision);
  plhs[8] = limb_array(mode_count, N, precision);
  plhs[9] = exponent_array(mode_count, N, precision);
  plhs[10] = mxCreateDoubleMatrix(1, 3, mxREAL);

  std::vector<double> zero_imag(point_count * 3, 0.0);
  const double *current_imag = mxGetPi(prhs[3]);
  if (current_imag == nullptr) current_imag = zero_imag.data();
  const double *wire=current_transport_wire(prhs[11],point_count,0);
  char error[1024] = {0};
  const int status = run_cuda(precision, N,
      static_cast<long long>(point_count), int(ring_start_count - 1),
      int(mode_count), mxGetPr(prhs[2]), mxGetPr(prhs[3]), current_imag,
      mxGetPr(prhs[4]),
      static_cast<const long long *>(mxGetData(prhs[5])), mxGetPr(prhs[6]),
      mxGetPr(prhs[7]), mxGetScalar(prhs[8]), mxGetScalar(prhs[9]),
      mxGetPr(plhs[0]), mxGetPi(plhs[0]), mxGetPr(plhs[1]), mxGetPi(plhs[1]),
      mxGetPr(plhs[2]), static_cast<long long *>(mxGetData(plhs[3])),
      mxGetPr(plhs[4]), static_cast<long long *>(mxGetData(plhs[5])),
      mxGetPr(plhs[6]), static_cast<long long *>(mxGetData(plhs[7])),
      mxGetPr(plhs[8]), static_cast<long long *>(mxGetData(plhs[9])),
      mxGetPr(plhs[10]), error, static_cast<int>(sizeof(error)),wire,mxGetNumberOfElements(prhs[11]));
  if (status != 0)
    mexErrMsgIdAndTxt("solver2:swe_from_currents_cuda:runtime",
                     "CUDA backend failed (%d): %s", status, error);
}
