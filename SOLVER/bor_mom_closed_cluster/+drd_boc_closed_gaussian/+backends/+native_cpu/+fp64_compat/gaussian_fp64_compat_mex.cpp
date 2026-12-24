#include "gaussian_fp64_compat_core.hpp"
#include "mex.h"

namespace {
mxArray *complex_matrix(mwSize rows) {
  return mxCreateDoubleMatrix(rows, 3, mxCOMPLEX);
}
} // namespace

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[]) {
  if(nrhs==0 && nlhs==1) {
    plhs[0]=mxCreateDoubleScalar(drd_gaussian_runtime::observed_threads().load());
    return;
  }
  if (nrhs != 14 || nlhs != 5)
    mexErrMsgIdAndTxt("solver2:gaussian_fp64_compat:usage",
                     "Invalid Gaussian FP64 call.");
  const mwSize point_count = mxGetM(prhs[0]);
  const mwSize quadrature_count = mxGetNumberOfElements(prhs[11]);
  if (mxGetN(prhs[0]) != 3 || mxGetNumberOfElements(prhs[1]) != 3 ||
      mxGetNumberOfElements(prhs[2]) != 9 || mxGetN(prhs[10]) != 3 ||
      mxGetNumberOfElements(prhs[12]) != quadrature_count)
    mexErrMsgIdAndTxt("solver2:gaussian_fp64_compat:size",
                     "Input array sizes are inconsistent.");

  plhs[0] = complex_matrix(point_count);
  plhs[1] = complex_matrix(point_count);
  plhs[2] = complex_matrix(point_count);
  plhs[3] = mxCreateDoubleScalar(0.0);
  plhs[4] = mxCreateDoubleScalar(0.0);
  drd_gaussian_fp64_compat::solve<double>(
      mxGetPr(prhs[0]), point_count, mxGetPr(prhs[1]), mxGetPr(prhs[2]),
      mxGetScalar(prhs[3]), mxGetScalar(prhs[4]),
      static_cast<int>(mxGetScalar(prhs[5])), mxGetScalar(prhs[6]) != 0.0,
      mxGetScalar(prhs[7]), mxGetScalar(prhs[8]), mxGetScalar(prhs[9]),
      mxGetPr(prhs[11]), mxGetPr(prhs[12]), quadrature_count,
      mxGetPr(prhs[10]), mxGetScalar(prhs[13]) != 0.0, mxGetPr(plhs[0]),
      mxGetPi(plhs[0]), mxGetPr(plhs[1]), mxGetPi(plhs[1]), mxGetPr(plhs[2]),
      mxGetPi(plhs[2]), mxGetPr(plhs[3]), mxGetPr(plhs[4]));
}
