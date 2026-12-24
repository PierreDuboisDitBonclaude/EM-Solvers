#include "mex.h"
#include "swe_field_mpfr_core.hpp"
#include "swe_field_mpfr_output_core.hpp"

#include <cstdint>
#include <string>

namespace {
std::string text_value(const mxArray *value) {
  char *raw = mxArrayToString(value);
  std::string result(raw == nullptr ? "" : raw);
  mxFree(raw);
  return result;
}
mxArray *complex_matrix(mwSize rows) {
  return mxCreateDoubleMatrix(rows, 3, mxCOMPLEX);
}
mxArray *component_matrix(mwSize rows, int component_count) {
  return mxCreateDoubleMatrix(rows, 3 * component_count, mxREAL);
}
mxArray *exponent_matrix(mwSize rows, int limbs) {
  return mxCreateNumericMatrix(rows, 3*limbs, mxINT64_CLASS, mxREAL);
}
} // namespace

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[]) {
  if(nrhs==6 && mxIsChar(prhs[0]) && text_value(prhs[0])=="output") {
    if(nlhs!=3) mexErrMsgIdAndTxt("swe_field:OutputContract","Expected three field payload outputs.");
    try {
      drd_mpfr::Api api(text_value(prhs[5]));
      drd_mpfr::context(api,static_cast<mpfr_prec_t>(mxGetScalar(prhs[4])));
      drd_swe_field_mpfr::output_core(prhs[1],prhs[2],prhs[3],plhs);
    } catch(const std::exception &error) {
      mexErrMsgIdAndTxt("swe_field:OutputContract","%s",error.what());
    }
    return;
  }
  if ((nrhs != 10 && nrhs != 14) ||
      (nlhs != 2 && nlhs != 3 && nlhs != 11 && nlhs != 12))
    mexErrMsgIdAndTxt("solver2:swe_field_mpfr:usage",
                      "Invalid SWE field MPFR call.");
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
          static_cast<mwSize>(mode_count * order_count))
    mexErrMsgIdAndTxt("solver2:swe_field_mpfr:size",
                      "Input array sizes are inconsistent.");
  plhs[0] = complex_matrix(point_count);
  plhs[1] = complex_matrix(point_count);
  const double precision_bits = mxGetScalar(prhs[8]);
  const int component_count =
      static_cast<int>((static_cast<long long>(precision_bits) + 52) / 53) + 1;
  const std::size_t coefficient_count =
      static_cast<std::size_t>(2 * mode_count * order_count);
  const double *q_real_limbs = nullptr;
  const std::int64_t *q_real_exponents = nullptr;
  const double *q_imag_limbs = nullptr;
  const std::int64_t *q_imag_exponents = nullptr;
  if (nrhs == 14) {
    if (!mxIsDouble(prhs[10]) || mxIsComplex(prhs[10]) ||
        !mxIsInt64(prhs[11]) || !mxIsDouble(prhs[12]) ||
        mxIsComplex(prhs[12]) || !mxIsInt64(prhs[13]) ||
        mxGetNumberOfElements(prhs[10]) !=
            coefficient_count * static_cast<std::size_t>(component_count) ||
        mxGetNumberOfElements(prhs[11]) !=
            coefficient_count * static_cast<std::size_t>(component_count) ||
        mxGetNumberOfElements(prhs[12]) !=
            coefficient_count * static_cast<std::size_t>(component_count) ||
        mxGetNumberOfElements(prhs[13]) !=
            coefficient_count * static_cast<std::size_t>(component_count))
      mexErrMsgIdAndTxt("solver2:swe_field_mpfr:precision_payload",
                        "The Hansen-Q precision payload is inconsistent.");
    q_real_limbs = mxGetPr(prhs[10]);
    q_real_exponents =
        static_cast<const std::int64_t *>(mxGetData(prhs[11]));
    q_imag_limbs = mxGetPr(prhs[12]);
    q_imag_exponents =
        static_cast<const std::int64_t *>(mxGetData(prhs[13]));
  }
  try {
    drd_mpfr::Api api(text_value(prhs[9]));
    if (nlhs >= 3)
      plhs[2] = mxCreateLogicalScalar(api.thread_safe());
    double *e_real_components = nullptr;
    double *e_imag_components = nullptr;
    double *h_real_components = nullptr;
    double *h_imag_components = nullptr;
    std::int64_t *e_real_exponents = nullptr;
    std::int64_t *e_imag_exponents = nullptr;
    std::int64_t *h_real_exponents = nullptr;
    std::int64_t *h_imag_exponents = nullptr;
    if (nlhs >= 11) {
      plhs[3] = component_matrix(point_count, component_count);
      plhs[4] = component_matrix(point_count, component_count);
      plhs[5] = component_matrix(point_count, component_count);
      plhs[6] = component_matrix(point_count, component_count);
      plhs[7] = exponent_matrix(point_count, component_count);
      plhs[8] = exponent_matrix(point_count, component_count);
      plhs[9] = exponent_matrix(point_count, component_count);
      plhs[10] = exponent_matrix(point_count, component_count);
      e_real_components = mxGetPr(plhs[3]);
      e_imag_components = mxGetPr(plhs[4]);
      h_real_components = mxGetPr(plhs[5]);
      h_imag_components = mxGetPr(plhs[6]);
      e_real_exponents =
          static_cast<std::int64_t *>(mxGetData(plhs[7]));
      e_imag_exponents =
          static_cast<std::int64_t *>(mxGetData(plhs[8]));
      h_real_exponents =
          static_cast<std::int64_t *>(mxGetData(plhs[9]));
      h_imag_exponents =
          static_cast<std::int64_t *>(mxGetData(plhs[10]));
    }
    int threads_used = 1;
    drd_swe_field_mpfr::solve(
        api, static_cast<mpfr_prec_t>(precision_bits), order_count,
        mxGetPr(prhs[0]), mxGetPi(prhs[0]), q_real_limbs, q_real_exponents,
        q_imag_limbs, q_imag_exponents, mxGetPr(prhs[1]), mxGetPr(prhs[2]),
        mxGetPr(prhs[3]), point_count, mxGetScalar(prhs[4]),
        mxGetScalar(prhs[5]), mxGetPr(prhs[6]), mxGetScalar(prhs[7]) != 0.0,
        mxGetPr(plhs[0]), mxGetPi(plhs[0]), mxGetPr(plhs[1]),
        mxGetPi(plhs[1]), e_real_components, e_real_exponents,
        e_imag_components, e_imag_exponents, h_real_components,
        h_real_exponents, h_imag_components, h_imag_exponents, packed_geometry, &threads_used);
    if (nlhs == 12) plhs[11] = mxCreateDoubleScalar(threads_used);
  } catch (const std::exception &error) {
    mexErrMsgIdAndTxt("solver2:swe_field_mpfr:runtime", "%s", error.what());
  }
}
