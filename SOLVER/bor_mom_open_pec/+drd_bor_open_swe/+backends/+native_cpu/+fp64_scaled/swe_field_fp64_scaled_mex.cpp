#include "mex.h"
#include "../../../+core/swe_field_scaled_native_core.hpp"
#include "../../../+core/swe_field_native_output_core.hpp"

#include <cstdint>

namespace {
mxArray *complex_matrix(mwSize rows) {
  return mxCreateDoubleMatrix(rows, 3, mxCOMPLEX);
}

mxArray *real_matrix(mwSize rows) {
  return mxCreateDoubleMatrix(rows, 3, mxREAL);
}

mxArray *exponent_matrix(mwSize rows) {
  return mxCreateNumericMatrix(rows, 3, mxINT64_CLASS, mxREAL);
}
} // namespace

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[]) {
  if(drd_swe_output::native_output_call<double>(nlhs,plhs,nrhs,prhs)) return;
  if ((nrhs != 8 && nrhs != 12) || (nlhs != 10 && nlhs != 11)) {
    mexErrMsgIdAndTxt(
        "solver2:swe_field_fp64_scaled:usage",
        "Inputs are Q, r, theta, phi, k, eta_admit, alpha, farfield and "
        "optional scaled Hansen-Q parts; ten outputs are required.");
  }
  const mwSize *dimensions = mxGetDimensions(prhs[0]);
  const int mode_count = static_cast<int>(dimensions[1]);
  const int order_count = static_cast<int>(dimensions[2]);
  const mwSize *gd = mxGetDimensions(prhs[1]);
  const int packed_geometry = mxGetNumberOfDimensions(prhs[1])==3 && gd[1]==40 ? 2 : (mxGetN(prhs[1])==24 ? 1 : 0);
  const mwSize point_count = packed_geometry ? mxGetM(prhs[1]) : mxGetNumberOfElements(prhs[1]);
  if (mode_count != 2 * order_count + 1 ||
      mxGetNumberOfElements(prhs[2]) != point_count ||
      mxGetNumberOfElements(prhs[3]) != point_count ||
      mxGetNumberOfElements(prhs[6]) !=
          static_cast<mwSize>(mode_count * order_count)) {
    mexErrMsgIdAndTxt("solver2:swe_field_fp64_scaled:size",
                      "Input array sizes are inconsistent.");
  }

  const std::size_t coefficient_count =
      static_cast<std::size_t>(2 * mode_count * order_count);
  const double *q_real_limbs = nullptr;
  const std::int64_t *q_real_exponents = nullptr;
  const double *q_imag_limbs = nullptr;
  const std::int64_t *q_imag_exponents = nullptr;
  if (nrhs == 12) {
    if (!mxIsDouble(prhs[8]) || mxIsComplex(prhs[8]) ||
        !mxIsInt64(prhs[9]) || !mxIsDouble(prhs[10]) ||
        mxIsComplex(prhs[10]) || !mxIsInt64(prhs[11]) ||
        mxGetNumberOfElements(prhs[8]) != coefficient_count ||
        mxGetNumberOfElements(prhs[9]) != coefficient_count ||
        mxGetNumberOfElements(prhs[10]) != coefficient_count ||
        mxGetNumberOfElements(prhs[11]) != coefficient_count) {
      mexErrMsgIdAndTxt(
          "solver2:swe_field_fp64_scaled:precision_payload",
          "The scaled Hansen-Q payload is inconsistent.");
    }
    q_real_limbs = mxGetPr(prhs[8]);
    q_real_exponents =
        static_cast<const std::int64_t *>(mxGetData(prhs[9]));
    q_imag_limbs = mxGetPr(prhs[10]);
    q_imag_exponents =
        static_cast<const std::int64_t *>(mxGetData(prhs[11]));
  }

  plhs[0] = complex_matrix(point_count);
  plhs[1] = complex_matrix(point_count);
  plhs[2] = real_matrix(point_count);
  plhs[3] = exponent_matrix(point_count);
  plhs[4] = real_matrix(point_count);
  plhs[5] = exponent_matrix(point_count);
  plhs[6] = real_matrix(point_count);
  plhs[7] = exponent_matrix(point_count);
  plhs[8] = real_matrix(point_count);
  plhs[9] = exponent_matrix(point_count);

  int threads_used=1;
  drd_swe_field_qd::solve<double>(
      order_count, mxGetPr(prhs[0]), mxGetPi(prhs[0]), q_real_limbs,
      q_real_exponents, q_imag_limbs, q_imag_exponents, mxGetPr(prhs[1]),
      mxGetPr(prhs[2]), mxGetPr(prhs[3]), point_count, mxGetScalar(prhs[4]),
      mxGetScalar(prhs[5]), mxGetPr(prhs[6]), mxGetScalar(prhs[7]) != 0.0,
      mxGetPr(plhs[0]), mxGetPi(plhs[0]), mxGetPr(plhs[1]),
      mxGetPi(plhs[1]), true, mxGetPr(plhs[2]),
      static_cast<std::int64_t *>(mxGetData(plhs[3])), mxGetPr(plhs[4]),
      static_cast<std::int64_t *>(mxGetData(plhs[5])), mxGetPr(plhs[6]),
      static_cast<std::int64_t *>(mxGetData(plhs[7])), mxGetPr(plhs[8]),
      static_cast<std::int64_t *>(mxGetData(plhs[9])), packed_geometry, &threads_used);
  if(nlhs==11) plhs[10]=mxCreateDoubleScalar(threads_used);
}
