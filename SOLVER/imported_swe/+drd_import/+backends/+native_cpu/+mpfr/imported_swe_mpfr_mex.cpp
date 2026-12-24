#include "mex.h"
#include "imported_swe_mpfr_core.hpp"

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
    mexErrMsgIdAndTxt("solver2:imported_swe_mpfr:type",
                      "%s must be a real double array.", name);
}

void require_complex_input(const mxArray *value, mwSize expected,
                           const char *name) {
  if (!mxIsDouble(value) || mxGetNumberOfElements(value) != expected)
    mexErrMsgIdAndTxt("solver2:imported_swe_mpfr:size",
                      "%s has an invalid size or type.", name);
}

struct PrecisionArrays {
  mxArray *payload;
  double *physical_limbs;
  std::int64_t *physical_exponents;
  double *real_limbs;
  std::int64_t *real_exponents;
  double *imag_limbs;
  std::int64_t *imag_exponents;
};

PrecisionArrays precision_payload(int order_count, int component_count,
                                  double precision_bits) {
  const char *fields[] = {"format_id", "precision", "precision_bits",
                          "component_count", "real_limb",
                          "real_exponent2", "imag_limb",
                          "imag_exponent2", "physical_limbs", "physical_exponents"};
  PrecisionArrays arrays{};
  arrays.payload = mxCreateStructMatrix(1, 1, 10, fields);
  mxSetField(arrays.payload, 0, "format_id",
             mxCreateString("drd_binary_limb_complex_v1"));
  mxSetField(arrays.payload, 0, "precision", mxCreateString("mpfr"));
  mxSetField(arrays.payload, 0, "precision_bits",
             mxCreateDoubleScalar(precision_bits));
  mxSetField(arrays.payload, 0, "component_count",
             mxCreateDoubleScalar(static_cast<double>(component_count)));
  const mwSize dimensions[4] = {2,
                                static_cast<mwSize>(2 * order_count + 1),
                                static_cast<mwSize>(order_count),
                                static_cast<mwSize>(component_count)};
  mxArray *real_limbs =
      mxCreateNumericArray(4, dimensions, mxDOUBLE_CLASS, mxREAL);
  mxArray *imag_limbs =
      mxCreateNumericArray(4, dimensions, mxDOUBLE_CLASS, mxREAL);
  mxArray *real_exponents =
      mxCreateNumericArray(4, dimensions, mxINT64_CLASS, mxREAL);
  mxArray *imag_exponents =
      mxCreateNumericArray(4, dimensions, mxINT64_CLASS, mxREAL);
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
  const mwSize physical_shape[3]={8,1,static_cast<mwSize>(component_count)};
  mxArray *pm=mxCreateNumericArray(3,physical_shape,mxDOUBLE_CLASS,mxREAL);
  mxArray *pe=mxCreateNumericArray(3,physical_shape,mxINT64_CLASS,mxREAL);
  arrays.physical_limbs=mxGetPr(pm);
  arrays.physical_exponents=static_cast<std::int64_t *>(mxGetData(pe));
  mxSetField(arrays.payload,0,"physical_limbs",pm);
  mxSetField(arrays.payload,0,"physical_exponents",pe);
  return arrays;
}
} // namespace

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[]) {
  if (nrhs != 14 || nlhs < 1 || nlhs > 4)
    mexErrMsgIdAndTxt("solver2:imported_swe_mpfr:usage",
                      "Invalid scaled MPFR Imported SWE call.");
  require_real_double(prhs[0], "N");
  require_real_double(prhs[1], "theta");
  require_real_double(prhs[2], "theta_weights");
  require_real_double(prhs[3], "phi");
  require_real_double(prhs[7], "radius");
  require_real_double(prhs[8], "k");
  require_real_double(prhs[9], "eta_0_admit");
  require_real_double(prhs[10], "maximum_m");
  require_real_double(prhs[11], "precision_bits");
  const int order_count = static_cast<int>(mxGetScalar(prhs[0]));
  const int theta_count = static_cast<int>(mxGetNumberOfElements(prhs[1]));
  const int phi_count = static_cast<int>(mxGetNumberOfElements(prhs[3]));
  const mwSize field_count =
      static_cast<mwSize>(theta_count) * static_cast<mwSize>(phi_count);
  if (order_count < 1 || theta_count < 2 || phi_count < 3 ||
      mxGetNumberOfElements(prhs[2]) != static_cast<mwSize>(theta_count))
    mexErrMsgIdAndTxt("solver2:imported_swe_mpfr:size",
                      "Grid array sizes are inconsistent.");
  const int input_components = mxGetNumberOfElements(prhs[4]) == field_count ? 0 :
      static_cast<int>((static_cast<long long>(mxGetScalar(prhs[11])) + 52) / 53) + 1;
  const mwSize packed_count = field_count * (input_components == 0 ? 1 : 2 * input_components + 2);
  require_complex_input(prhs[4], packed_count, "E_r");
  require_complex_input(prhs[5], packed_count, "E_theta");
  require_complex_input(prhs[6], packed_count, "E_phi");

  require_real_double(prhs[13], "precision_inputs");
  if (mxGetNumberOfElements(prhs[13]) != static_cast<mwSize>(16+theta_count+phi_count)*2*input_components)
    mexErrMsgIdAndTxt("imported_swe:PrecisionInputSize","Invalid scalar/node precision buffer.");
  int observed_threads = 1;
  const mwSize dimensions[3] = {2, static_cast<mwSize>(2 * order_count + 1),
                                static_cast<mwSize>(order_count)};
  plhs[0] = mxCreateNumericArray(3, dimensions, mxDOUBLE_CLASS, mxCOMPLEX);
  const double precision_bits = mxGetScalar(prhs[11]);
  const int component_count = static_cast<int>(
      (static_cast<long long>(precision_bits) + 52) / 53) + 1;
  PrecisionArrays payload{};
  if (nlhs >= 3) {
    payload = precision_payload(order_count, component_count, precision_bits);
    plhs[2] = payload.payload;
  }
  try {
    drd_mpfr::Api api(text_value(prhs[12]));
    if (nlhs >= 2)
      plhs[1] = mxCreateLogicalScalar(api.thread_safe());
    drd_imported_swe_mpfr::solve(
        api, static_cast<mpfr_prec_t>(mxGetScalar(prhs[11])), order_count,
        mxGetPr(prhs[1]), mxGetPr(prhs[2]), theta_count, mxGetPr(prhs[3]),
        phi_count, mxGetPr(prhs[4]), mxGetPi(prhs[4]), mxGetPr(prhs[5]),
        mxGetPi(prhs[5]), mxGetPr(prhs[6]), mxGetPi(prhs[6]),
        mxIsInf(mxGetScalar(prhs[7])), mxGetScalar(prhs[7]),
        mxGetScalar(prhs[8]), mxGetScalar(prhs[9]),
        static_cast<int>(mxGetScalar(prhs[10])), mxGetPr(plhs[0]),
        mxGetPi(plhs[0]), payload.real_limbs, payload.real_exponents,
        payload.imag_limbs, payload.imag_exponents, input_components, mxGetPr(prhs[13]), &observed_threads,payload.physical_limbs,payload.physical_exponents);
  } catch (const std::exception &error) {
    mexErrMsgIdAndTxt("solver2:imported_swe_mpfr:runtime", "%s",
                      error.what());
  }
  if (nlhs >= 4) plhs[3] = mxCreateDoubleScalar(observed_threads);
}
