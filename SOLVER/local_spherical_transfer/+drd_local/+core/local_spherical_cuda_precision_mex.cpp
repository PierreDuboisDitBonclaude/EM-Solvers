#include "mex.h"
#include "current_transport_mex.hpp"

#include <vector>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

using RunCuda = int (*)(int,int,int,int,int,int,const double*,const double*,
    const double*,const double*,const int*,const double*,const double*,
    const double*,int,double,double,double,double,double,double,double*,
    double*,double*,double*,double*,double*,double*,double*,double*,
    long long*,double*,long long*,double*,long long*,double*,long long*,
    double*,char*,int,const double*,long long,double*,long long*);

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
  if (library != nullptr) run_cuda = reinterpret_cast<RunCuda>(
      GetProcAddress(library, "local_spherical_cuda_transport_run"));
#else
  library = dlopen(path, RTLD_NOW);
  if (library != nullptr) run_cuda = reinterpret_cast<RunCuda>(
      dlsym(library, "local_spherical_cuda_transport_run"));
#endif
  if (library != nullptr) mexLock();
}

mxArray *complex_array(mwSize rows, mwSize columns) {
  return mxCreateNumericMatrix(rows, columns, mxDOUBLE_CLASS, mxCOMPLEX);
}
mxArray *limb_array(mwSize rows, mwSize columns, mwSize limbs,
                    mxClassID type) {
  const mwSize dimensions[3] = {rows, columns, limbs};
  return mxCreateNumericArray(3, dimensions, type, mxREAL);
}
const double *imaginary(const mxArray *value, std::vector<double> &zeros) {
  const double *data = mxGetPi(value);
  return data == nullptr ? zeros.data() : data;
}
double imag_scalar(const mxArray *value) {
  return mxGetPi(value) == nullptr ? 0.0 : mxGetPi(value)[0];
}
}

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[]) {
  if (nrhs != 16 || nlhs != 15)
    mexErrMsgIdAndTxt("solver2:local_spherical_cuda:usage",
                     "Invalid CUDA local-spherical call.");
  char *path = mxArrayToString(prhs[0]);
  if (path == nullptr) mexErrMsgIdAndTxt("solver2:local_spherical_cuda:path",
                                         "Invalid CUDA library path.");
  load_backend(path); mxFree(path);
  if (library == nullptr || run_cuda == nullptr)
    mexErrMsgIdAndTxt("solver2:local_spherical_cuda:load",
                     "Could not load the solver-local CUDA backend.");

  const int N = static_cast<int>(mxGetScalar(prhs[1]));
  const int source_count = static_cast<int>(mxGetM(prhs[2]));
  const int target_count = static_cast<int>(mxGetM(prhs[6]));
  const int ring_count = static_cast<int>(mxGetNumberOfElements(prhs[5])) - 1;
  const int mode_count = static_cast<int>(mxGetNumberOfElements(prhs[8]));
  const int precision = static_cast<int>(mxGetScalar(prhs[14]));
  if (N < 1 || source_count < 1 || target_count < 1 || ring_count < 1 ||
      mode_count < 1 || mxGetN(prhs[2]) != 3 || mxGetN(prhs[6]) != 3 ||
      mxGetNumberOfElements(prhs[3]) != static_cast<mwSize>(source_count*3) ||
      mxGetNumberOfElements(prhs[4]) != static_cast<mwSize>(source_count) ||
      !mxIsInt32(prhs[5]) || mxGetNumberOfElements(prhs[7]) != 3 ||
      (precision != 1 && precision != 2 && precision != 4))
    mexErrMsgIdAndTxt("solver2:local_spherical_cuda:size",
                     "Input arrays or precision are inconsistent.");

  plhs[0] = complex_array(target_count, 3);
  plhs[1] = complex_array(target_count, 3);
  plhs[2] = complex_array(mode_count, N);
  plhs[3] = complex_array(mode_count, N);
  for (int output = 4; output < 12; output += 2) {
    plhs[output] = limb_array(mode_count, N, precision, mxDOUBLE_CLASS);
    plhs[output + 1] = limb_array(mode_count, N, precision, mxINT64_CLASS);
  }
  plhs[12] = mxCreateDoubleMatrix(1, 1, mxREAL);
  const double *wire=current_transport_wire(prhs[15],source_count,target_count);
  const mwSize fd[4]={static_cast<mwSize>(target_count),3,static_cast<mwSize>(precision),4};
  plhs[13]=mxCreateNumericArray(4,fd,mxDOUBLE_CLASS,mxREAL);
  plhs[14]=mxCreateNumericArray(4,fd,mxINT64_CLASS,mxREAL);
  std::vector<double> zeros(static_cast<size_t>(source_count)*3, 0.0);
  char error[1024] = {0};
  const int status = run_cuda(precision, N, source_count, target_count,
      ring_count, mode_count, mxGetPr(prhs[2]), mxGetPr(prhs[3]),
      imaginary(prhs[3], zeros), mxGetPr(prhs[4]),
      static_cast<const int *>(mxGetData(prhs[5])), mxGetPr(prhs[6]),
      mxGetPr(prhs[7]), mxGetPr(prhs[8]),
      static_cast<int>(mxGetScalar(prhs[9])), mxGetPr(prhs[10])[0],
      imag_scalar(prhs[10]), mxGetPr(prhs[11])[0], imag_scalar(prhs[11]),
      mxGetScalar(prhs[12]), mxGetScalar(prhs[13]),
      mxGetPr(plhs[0]), mxGetPi(plhs[0]), mxGetPr(plhs[1]), mxGetPi(plhs[1]),
      mxGetPr(plhs[2]), mxGetPi(plhs[2]), mxGetPr(plhs[3]), mxGetPi(plhs[3]),
      mxGetPr(plhs[4]), static_cast<long long *>(mxGetData(plhs[5])),
      mxGetPr(plhs[6]), static_cast<long long *>(mxGetData(plhs[7])),
      mxGetPr(plhs[8]), static_cast<long long *>(mxGetData(plhs[9])),
      mxGetPr(plhs[10]), static_cast<long long *>(mxGetData(plhs[11])),
      mxGetPr(plhs[12]), error, static_cast<int>(sizeof(error)),wire,mxGetNumberOfElements(prhs[15]),
      mxGetPr(plhs[13]),static_cast<long long*>(mxGetData(plhs[14])));
  if (status != 0)
    mexErrMsgIdAndTxt("solver2:local_spherical_cuda:runtime",
                     "CUDA backend failed (%d): %s", status, error);
  // Forbidden n < |m| entries are exact zeros, including their transport limbs.
  for (int mi=0;mi<mode_count;++mi) {
    const int first=static_cast<int>(std::abs(mxGetPr(prhs[8])[mi]));
    for (int n=1;n<first && n<=N;++n) {
      const std::size_t slot=mi+mode_count*(n-1);
      for (int q=2;q<4;++q) { mxGetPr(plhs[q])[slot]=0; mxGetPi(plhs[q])[slot]=0; }
      for (int limb=0;limb<precision;++limb) {
        const std::size_t i=slot+mode_count*N*limb;
        for (int q=4;q<12;q+=2) {
          mxGetPr(plhs[q])[i]=0;
          static_cast<long long*>(mxGetData(plhs[q+1]))[i]=0;
        }
      }
    }
  }
}
