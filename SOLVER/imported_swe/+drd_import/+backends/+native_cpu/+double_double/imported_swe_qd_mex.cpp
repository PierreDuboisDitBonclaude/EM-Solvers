#include "mex.h"
#include "../../../+core/imported_swe_scaled_native_core.hpp"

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
    mexErrMsgIdAndTxt("solver2:imported_swe_qd:type",
                      "%s must be a real double array.", name);
}

void require_complex_input(const mxArray *value, mwSize expected,
                           const char *name) {
  if (!mxIsDouble(value) || mxGetNumberOfElements(value) != expected)
    mexErrMsgIdAndTxt("solver2:imported_swe_qd:size",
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
                                  const std::string &precision) {
  const char *fields[] = {"format_id", "precision", "precision_bits",
                          "component_count", "real_limb",
                          "real_exponent2", "imag_limb",
                          "imag_exponent2", "physical_limbs", "physical_exponents"};
  PrecisionArrays arrays{};
  arrays.payload = mxCreateStructMatrix(1, 1, 10, fields);
  mxSetField(arrays.payload, 0, "format_id",
             mxCreateString("drd_binary_limb_complex_v1"));
  mxSetField(arrays.payload, 0, "precision", mxCreateString(precision.c_str()));
  mxSetField(arrays.payload, 0, "precision_bits",
             mxCreateDoubleScalar(component_count == 2 ? 106.0 : 212.0));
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
  if (nrhs != 13 || (nlhs < 1 || nlhs > 3))
    mexErrMsgIdAndTxt("solver2:imported_swe_qd:usage",
                      "Invalid scaled DD/QD Imported SWE call.");
  require_real_double(prhs[0], "N");
  require_real_double(prhs[1], "theta");
  require_real_double(prhs[2], "theta_weights");
  require_real_double(prhs[3], "phi");
  require_real_double(prhs[7], "radius");
  require_real_double(prhs[8], "k");
  require_real_double(prhs[9], "eta_0_admit");
  require_real_double(prhs[10], "maximum_m");
  const int order_count = static_cast<int>(mxGetScalar(prhs[0]));
  const int theta_count = static_cast<int>(mxGetNumberOfElements(prhs[1]));
  const int phi_count = static_cast<int>(mxGetNumberOfElements(prhs[3]));
  const mwSize field_count =
      static_cast<mwSize>(theta_count) * static_cast<mwSize>(phi_count);
  if (order_count < 1 || theta_count < 2 || phi_count < 3 ||
      mxGetNumberOfElements(prhs[2]) != static_cast<mwSize>(theta_count))
    mexErrMsgIdAndTxt("solver2:imported_swe_qd:size",
                      "Grid array sizes are inconsistent.");
  const int input_components = mxGetNumberOfElements(prhs[4]) == field_count ? 0 : (text_value(prhs[11]) == "double_double" ? 2 : 4);
  const mwSize packed_count = field_count * (input_components == 0 ? 1 : 2 * input_components + 2);
  require_complex_input(prhs[4], packed_count, "E_r");
  require_complex_input(prhs[5], packed_count, "E_theta");
  require_complex_input(prhs[6], packed_count, "E_phi");

  require_real_double(prhs[12], "precision_inputs");
  if (mxGetNumberOfElements(prhs[12]) != static_cast<mwSize>(16+theta_count+phi_count)*2*input_components)
    mexErrMsgIdAndTxt("imported_swe:PrecisionInputSize","Invalid scalar/node precision buffer.");
  int observed_threads = 1;
  const mwSize dimensions[3] = {2, static_cast<mwSize>(2 * order_count + 1),
                                static_cast<mwSize>(order_count)};
  plhs[0] = mxCreateNumericArray(3, dimensions, mxDOUBLE_CLASS, mxCOMPLEX);
  const bool farfield = mxIsInf(mxGetScalar(prhs[7]));
  const int maximum_m = static_cast<int>(mxGetScalar(prhs[10]));
  const std::string precision = text_value(prhs[11]);
  const int component_count = precision == "double_double" ? 2 : 4;
  PrecisionArrays payload{};
  if (nlhs >= 2) {
    payload = precision_payload(order_count, component_count, precision);
    plhs[1] = payload.payload;
  }
  try {
  if (precision == "double_double") {
    drd_imported_swe_scaled::solve<dd_real>(
        order_count, mxGetPr(prhs[1]), mxGetPr(prhs[2]), theta_count,
        mxGetPr(prhs[3]), phi_count, mxGetPr(prhs[4]), mxGetPi(prhs[4]),
        mxGetPr(prhs[5]), mxGetPi(prhs[5]), mxGetPr(prhs[6]),
        mxGetPi(prhs[6]), farfield, mxGetScalar(prhs[7]),
        mxGetScalar(prhs[8]), mxGetScalar(prhs[9]), maximum_m,
        mxGetPr(plhs[0]), mxGetPi(plhs[0]), payload.real_limbs,
        payload.real_exponents, payload.imag_limbs, payload.imag_exponents, true, input_components, mxGetPr(prhs[12]), &observed_threads,payload.physical_limbs,payload.physical_exponents);
  } else if (precision == "quad_double") {
    drd_imported_swe_scaled::solve<qd_real>(
        order_count, mxGetPr(prhs[1]), mxGetPr(prhs[2]), theta_count,
        mxGetPr(prhs[3]), phi_count, mxGetPr(prhs[4]), mxGetPi(prhs[4]),
        mxGetPr(prhs[5]), mxGetPi(prhs[5]), mxGetPr(prhs[6]),
        mxGetPi(prhs[6]), farfield, mxGetScalar(prhs[7]),
        mxGetScalar(prhs[8]), mxGetScalar(prhs[9]), maximum_m,
        mxGetPr(plhs[0]), mxGetPi(plhs[0]), payload.real_limbs,
        payload.real_exponents, payload.imag_limbs, payload.imag_exponents, true, input_components, mxGetPr(prhs[12]), &observed_threads,payload.physical_limbs,payload.physical_exponents);
  } else {
    mexErrMsgIdAndTxt("solver2:imported_swe_qd:precision",
                      "Unknown QD precision.");
  }
  } catch (const std::exception &e) {
    mexErrMsgIdAndTxt("imported_swe:PrecisionRuntime","%s",e.what());
  }
  if (nlhs >= 3) plhs[2] = mxCreateDoubleScalar(observed_threads);
}
