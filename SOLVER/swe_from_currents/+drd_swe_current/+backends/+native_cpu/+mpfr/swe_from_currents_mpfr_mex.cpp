#include "mex.h"
#include "../../../+core/current_transport_mex.hpp"
#include "swe_from_currents_mpfr_core.hpp"

#include <cstdint>
#include <string>

namespace {
std::string text_value(const mxArray *value) {
  char *raw = mxArrayToString(value);
  std::string result(raw == nullptr ? "" : raw);
  mxFree(raw);
  return result;
}

void require_real_double(const mxArray *value, const char *name) {
  if (!mxIsDouble(value) || mxIsComplex(value))
    mexErrMsgIdAndTxt("solver2:swe_from_currents_mpfr:type",
                      "%s must be a real double array.", name);
}

struct PrecisionArrays {
  mxArray *payload;
  double *real_limbs;
  std::int64_t *real_exponents;
  double *imag_limbs;
  std::int64_t *imag_exponents;
};

PrecisionArrays precision_payload(mwSize mode_count, mwSize order_count,
                                  int component_count, double precision_bits) {
  const char *fields[] = {"format_id", "precision", "precision_bits",
                          "component_count", "real_limb",
                          "real_exponent2", "imag_limb",
                          "imag_exponent2"};
  PrecisionArrays arrays{};
  arrays.payload = mxCreateStructMatrix(1, 1, 8, fields);
  mxSetField(arrays.payload, 0, "format_id",
             mxCreateString("drd_binary_limb_complex_v1"));
  mxSetField(arrays.payload, 0, "precision", mxCreateString("mpfr"));
  mxSetField(arrays.payload, 0, "precision_bits",
             mxCreateDoubleScalar(precision_bits));
  mxSetField(arrays.payload, 0, "component_count",
             mxCreateDoubleScalar(static_cast<double>(component_count)));
  const mwSize dimensions[3] = {mode_count, order_count,
                                static_cast<mwSize>(component_count)};
  mxArray *real_limbs =
      mxCreateNumericArray(3, dimensions, mxDOUBLE_CLASS, mxREAL);
  mxArray *imag_limbs =
      mxCreateNumericArray(3, dimensions, mxDOUBLE_CLASS, mxREAL);
  mxArray *real_exponents =
      mxCreateNumericArray(3, dimensions, mxINT64_CLASS, mxREAL);
  mxArray *imag_exponents =
      mxCreateNumericArray(3, dimensions, mxINT64_CLASS, mxREAL);
  arrays.real_limbs = mxGetPr(real_limbs);
  arrays.imag_limbs = mxGetPr(imag_limbs);
  arrays.real_exponents =
      static_cast<std::int64_t *>(mxGetData(real_exponents));
  arrays.imag_exponents =
      static_cast<std::int64_t *>(mxGetData(imag_exponents));
  mxSetField(arrays.payload, 0, "real_limb", real_limbs);
  mxSetField(arrays.payload, 0, "real_exponent2", real_exponents);
  mxSetField(arrays.payload, 0, "imag_limb", imag_limbs);
  mxSetField(arrays.payload, 0, "imag_exponent2", imag_exponents);
  return arrays;
}
} // namespace

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[]) {
  current_transport_keep_openmp_runtime();
  if ((nrhs != 11 && nrhs != 12 && nrhs != 13) || (nlhs != 2 && nlhs != 3 && nlhs != 5 && nlhs != 6))
    mexErrMsgIdAndTxt("solver2:swe_from_currents_mpfr:usage",
                      "Invalid scaled MPFR Hansen projection call.");

  require_real_double(prhs[0], "N");
  require_real_double(prhs[1], "xyz_local_m");
  if (!mxIsDouble(prhs[2]))
    mexErrMsgIdAndTxt("solver2:swe_from_currents_mpfr:type",
                      "current_local_Apm must be a double array.");
  require_real_double(prhs[3], "dS_m2");
  require_real_double(prhs[4], "ring_id");
  require_real_double(prhs[5], "center_local_xyz_m");
  require_real_double(prhs[6], "active_m");
  require_real_double(prhs[7], "k");
  require_real_double(prhs[8], "eta_0_imp");
  require_real_double(prhs[9], "precision_bits");

  const int order_count = static_cast<int>(mxGetScalar(prhs[0]));
  const mwSize point_count = mxGetM(prhs[1]);
  drd_swe_project_qd::precise_input = drd_swe_project_qd::CurrentTransport(
      current_transport_wire(nrhs>11 ? prhs[11] : nullptr,
                             point_count,0));
  const int mode_count = static_cast<int>(mxGetNumberOfElements(prhs[6]));
  if (order_count < 1 || mxGetN(prhs[1]) != 3 ||
      mxGetM(prhs[2]) != point_count || mxGetN(prhs[2]) != 3 ||
      mxGetNumberOfElements(prhs[3]) != point_count ||
      mxGetNumberOfElements(prhs[4]) != point_count ||
      mxGetNumberOfElements(prhs[5]) != 3 || mode_count < 1)
    mexErrMsgIdAndTxt("solver2:swe_from_currents_mpfr:size",
                      "Input array sizes are inconsistent.");

  plhs[0] = mxCreateDoubleMatrix(mode_count, order_count, mxCOMPLEX);
  plhs[1] = mxCreateDoubleMatrix(mode_count, order_count, mxCOMPLEX);
  const double precision_bits = mxGetScalar(prhs[9]);
  const int component_count =
      static_cast<int>((static_cast<long long>(precision_bits) + 52) / 53) + 1;
  PrecisionArrays first{};
  PrecisionArrays second{};
  if (nlhs >= 5) {
    first = precision_payload(mode_count, order_count, component_count,
                              precision_bits);
    second = precision_payload(mode_count, order_count, component_count,
                               precision_bits);
    plhs[3] = first.payload;
    plhs[4] = second.payload;
  }
  try {
    drd_mpfr::Api api(text_value(prhs[10]));
    if (nlhs >= 3)
      plhs[2] = mxCreateLogicalScalar(api.thread_safe());
    if(nrhs==13 && mxGetScalar(prhs[12])!=0) {
      drd_mpfr::context(api,static_cast<mpfr_prec_t>(precision_bits));
      drd_swe_project_qd::spectrum_energies<drd_mpfr::Real>(
          mxGetPr(prhs[1]),mxGetPr(prhs[2]),mxGetPi(prhs[2]),mxGetPr(prhs[3]),
          mxGetPr(prhs[4]),mxGetPr(prhs[5]),point_count,mxGetPr(prhs[6]),
          mode_count,mxGetPr(plhs[0]),api.thread_safe());
    } else drd_swe_project_mpfr::solve(
        api, static_cast<mpfr_prec_t>(mxGetScalar(prhs[9])), order_count,
        mxGetPr(prhs[1]), mxGetPr(prhs[2]), mxGetPi(prhs[2]),
        mxGetPr(prhs[3]), mxGetPr(prhs[4]), mxGetPr(prhs[5]), point_count,
        mxGetPr(prhs[6]), mode_count, mxGetScalar(prhs[7]),
        mxGetScalar(prhs[8]), mxGetPr(plhs[0]), mxGetPi(plhs[0]),
        mxGetPr(plhs[1]), mxGetPi(plhs[1]), first.real_limbs,
        first.real_exponents, first.imag_limbs, first.imag_exponents,
        second.real_limbs, second.real_exponents, second.imag_limbs,
        second.imag_exponents);
    if(nlhs>=6) plhs[5]=mxCreateDoubleScalar(drd_swe_project_qd::last_openmp_threads_used);
  } catch (const std::exception &error) {
    mexErrMsgIdAndTxt("solver2:swe_from_currents_mpfr:runtime", "%s",
                      error.what());
  }
}
