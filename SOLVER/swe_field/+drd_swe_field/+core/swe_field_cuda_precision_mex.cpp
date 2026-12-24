#include "mex.h"

#include <cstdint>
#include <vector>
#include "swe_field_output_mex.hpp"

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

using SweFieldCuda = int (*)(int, int, long long, const double *,
    const double *, const double *, const long long *, const double *,
    const long long *, const double *, const double *, const double *,
    double, double, int, double *, double *, double *, double *, double *,
    double *, double *, double *, long long *, long long *, long long *,
    long long *, double *, char *, int);

#ifdef _WIN32
static HMODULE library = nullptr;
#else
static void *library = nullptr;
#endif
static SweFieldCuda run_cuda = nullptr;
using SweFieldOutput = int (*)(int,long long,const double *,drd_swe_output::Config,
    double *,long long *,char *,int);
static SweFieldOutput run_output = nullptr;

namespace {
void load_backend(const char *path) {
  if (library != nullptr) return;
#ifdef _WIN32
  library = LoadLibraryA(path);
  if (library != nullptr)
    run_cuda = reinterpret_cast<SweFieldCuda>(
        GetProcAddress(library, "swe_field_cuda_precision_transport_v3"));
  if (library != nullptr) run_output=reinterpret_cast<SweFieldOutput>(GetProcAddress(library,"swe_field_cuda_output_v1"));
#else
  library = dlopen(path, RTLD_NOW);
  if (library != nullptr)
    run_cuda = reinterpret_cast<SweFieldCuda>(
        dlsym(library, "swe_field_cuda_precision_transport_v3"));
  if (library != nullptr) run_output=reinterpret_cast<SweFieldOutput>(dlsym(library,"swe_field_cuda_output_v1"));
#endif
  if (library != nullptr) mexLock();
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
}  // namespace

void mexFunction(int nlhs, mxArray *plhs[], int nrhs,
                 const mxArray *prhs[]) {
  if(nrhs==6 && mxIsChar(prhs[1])) {
    try {
      if(nlhs!=3) throw std::runtime_error("CUDA output requires three retained outputs.");
      char *path=mxArrayToString(prhs[0]);
      if(!path) throw std::runtime_error("Missing CUDA output library path.");
      load_backend(path); mxFree(path);
      if(!run_output) throw std::runtime_error("Rebuild the solver-local CUDA output core.");
      drd_swe_output::Job job(prhs[2],prhs[3],prhs[4],int(mxGetScalar(prhs[5])),0);
      char error[1024]={0};
      const int status=run_output(job.limbs,job.count,job.input.data(),job.cfg,
          job.parts.data(),job.exponents.data(),error,sizeof(error));
      if(status) throw std::runtime_error(error);
      job.outputs(plhs);
    } catch(const std::exception &e) { mexErrMsgIdAndTxt("swe_field:CUDAOutputCore","%s",e.what()); }
    return;
  }
  if ((nrhs != 9 && nrhs != 13) || nlhs != 11)
    mexErrMsgIdAndTxt("solver2:swe_field_cuda:usage",
                     "Invalid CUDA SWE-field call.");
  char *path = mxArrayToString(prhs[0]);
  if (path == nullptr)
    mexErrMsgIdAndTxt("solver2:swe_field_cuda:path",
                     "Invalid CUDA library path.");
  load_backend(path);
  mxFree(path);
  if (library == nullptr)
    mexErrMsgIdAndTxt("solver2:swe_field_cuda:load",
                     "Could not load the solver-local CUDA library.");
  if (run_cuda == nullptr)
    mexErrMsgIdAndTxt("solver2:swe_field_cuda:symbol",
                     "CUDA SWE-field entry point is missing.");

  const mwSize *dimensions = mxGetDimensions(prhs[1]);
  const int order_N = static_cast<int>(dimensions[2]);
  const int mode_count = static_cast<int>(dimensions[1]);
  const mwSize point_count = mxGetM(prhs[2]);
  if (mxGetNumberOfDimensions(prhs[2])!=3 || mxGetDimensions(prhs[2])[1]!=40)
    mexErrMsgIdAndTxt("swe_field:GeometryPayload", "Expected a packed point geometry buffer.");
  if (mxGetNumberOfDimensions(prhs[1]) != 3 || dimensions[0] != 2 ||
      mode_count != 2 * order_N + 1 || point_count < 1 ||
      mxGetNumberOfElements(prhs[3]) != point_count ||
      mxGetNumberOfElements(prhs[4]) != point_count)
    mexErrMsgIdAndTxt("solver2:swe_field_cuda:size",
                     "Input array sizes are inconsistent.");
  const int precision = static_cast<int>(mxGetScalar(prhs[8]));
  if (precision != 1 && precision != 2 && precision != 4)
    mexErrMsgIdAndTxt("solver2:swe_field_cuda:precision",
                     "Precision code must be 1, 2 or 4.");
  const std::size_t q_count = mxGetNumberOfElements(prhs[1]);
  const double *q_real_limbs = nullptr;
  const long long *q_real_exponents = nullptr;
  const double *q_imag_limbs = nullptr;
  const long long *q_imag_exponents = nullptr;
  if (nrhs == 13) {
    const std::size_t expected = q_count * std::size_t(precision);
    if (!mxIsDouble(prhs[9]) || mxIsComplex(prhs[9]) ||
        !mxIsInt64(prhs[10]) || !mxIsDouble(prhs[11]) ||
        mxIsComplex(prhs[11]) || !mxIsInt64(prhs[12]) ||
        mxGetNumberOfElements(prhs[9]) != expected ||
        mxGetNumberOfElements(prhs[10]) != expected ||
        mxGetNumberOfElements(prhs[11]) != expected ||
        mxGetNumberOfElements(prhs[12]) != expected)
      mexErrMsgIdAndTxt("solver2:swe_field_cuda:payload",
                       "The Hansen-Q precision payload is inconsistent.");
    q_real_limbs = mxGetPr(prhs[9]);
    q_real_exponents =
        static_cast<const long long *>(mxGetData(prhs[10]));
    q_imag_limbs = mxGetPr(prhs[11]);
    q_imag_exponents =
        static_cast<const long long *>(mxGetData(prhs[12]));
  }

  plhs[0] = complex_matrix(point_count);
  plhs[1] = complex_matrix(point_count);
  for (int index = 2; index < 6; ++index)
    plhs[index] = component_matrix(point_count);
  for (int index = 6; index < 10; ++index)
    plhs[index] = exponent_matrix(point_count);
  plhs[10] = mxCreateDoubleMatrix(1, 3, mxREAL);

  std::vector<double> zero_imag(q_count, 0.0);
  const double *q_imag = mxGetPi(prhs[1]);
  if (q_imag == nullptr) q_imag = zero_imag.data();
  char error[1024] = {0};
  const int status = run_cuda(precision, order_N,
      static_cast<long long>(point_count), mxGetPr(prhs[1]), q_imag,
      q_real_limbs, q_real_exponents, q_imag_limbs, q_imag_exponents,
      mxGetPr(prhs[2]), mxGetPr(prhs[3]), mxGetPr(prhs[4]),
      mxGetScalar(prhs[5]), mxGetScalar(prhs[6]),
      mxIsLogicalScalarTrue(prhs[7]) ? 1 : 0,
      mxGetPr(plhs[0]), mxGetPi(plhs[0]), mxGetPr(plhs[1]),
      mxGetPi(plhs[1]), mxGetPr(plhs[2]), mxGetPr(plhs[3]),
      mxGetPr(plhs[4]), mxGetPr(plhs[5]),
      static_cast<long long *>(mxGetData(plhs[6])),
      static_cast<long long *>(mxGetData(plhs[7])),
      static_cast<long long *>(mxGetData(plhs[8])),
      static_cast<long long *>(mxGetData(plhs[9])), mxGetPr(plhs[10]),
      error, static_cast<int>(sizeof(error)));
  if (status != 0)
    mexErrMsgIdAndTxt("solver2:swe_field_cuda:runtime",
                     "CUDA backend failed (%d): %s", status, error);
}
