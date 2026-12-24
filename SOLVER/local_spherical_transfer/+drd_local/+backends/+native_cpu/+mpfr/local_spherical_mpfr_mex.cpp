#include "mex.h"
#include "../../../+core/current_transport_mex.hpp"
#include "local_spherical_mpfr_core.hpp"
#include "../../../+core/local_native_openmp_mex.hpp"

#include <cstdint>
#include <string>

namespace {
std::string text_value(const mxArray *value) {
  char *raw = mxArrayToString(value);
  std::string result(raw == nullptr ? "" : raw);
  mxFree(raw);
  return result;
}

void require_real_double(const mxArray *value, mwSize count,
                         const char *name) {
  if (!mxIsDouble(value) || mxIsComplex(value) ||
      mxGetNumberOfElements(value) != count)
    mexErrMsgIdAndTxt("solver2:local_spherical_mpfr:size",
                      "%s has an invalid size or type.", name);
}

void require_complex_double(const mxArray *value, mwSize count,
                            const char *name) {
  if (!mxIsDouble(value) || mxGetNumberOfElements(value) != count)
    mexErrMsgIdAndTxt("solver2:local_spherical_mpfr:size",
                      "%s has an invalid size or type.", name);
}

struct PrecisionArrays {
  mxArray *payload;
  double *real_limbs;
  std::int64_t *real_exponents;
  double *imag_limbs;
  std::int64_t *imag_exponents;
};

PrecisionArrays precision_payload(mwSize mode_count, mwSize order_count,
                                  int component_count,
                                  double precision_bits) {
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
  if ((nrhs != 15 && nrhs != 16 && nrhs != 17) || nlhs < 4 || nlhs > 11 || nlhs == 6 || nlhs == 8)
    mexErrMsgIdAndTxt("solver2:local_spherical_mpfr:usage",
                      "Invalid scaled MPFR local-spherical call.");
  const int threads=local_native_thread_request(nrhs>16 ? prhs[16] : nullptr);
  const int maximum_before=local_native_max_threads();
  require_real_double(prhs[0], 1, "N");
  const int order_count = static_cast<int>(mxGetScalar(prhs[0]));
  if (!mxIsDouble(prhs[1]) || mxIsComplex(prhs[1]) || mxGetN(prhs[1]) != 3)
    mexErrMsgIdAndTxt("solver2:local_spherical_mpfr:size",
                      "source_xyz must be an N-by-3 real array.");
  if (!mxIsDouble(prhs[5]) || mxIsComplex(prhs[5]) || mxGetN(prhs[5]) != 3)
    mexErrMsgIdAndTxt("solver2:local_spherical_mpfr:size",
                      "target_xyz must be an N-by-3 real array.");
  const mwSize source_count = mxGetM(prhs[1]);
  const mwSize target_count = mxGetM(prhs[5]);
  drd_local_spherical_scaled::precise_input = drd_local_spherical_scaled::CurrentTransport(
      current_transport_wire(nrhs>15 ? prhs[15] : nullptr,
                             source_count,target_count));
  require_complex_double(prhs[2], source_count * 3, "J");
  require_real_double(prhs[3], source_count, "weights");
  require_real_double(prhs[4], source_count, "ring_id");
  require_real_double(prhs[6], 3, "center");
  if (!mxIsDouble(prhs[7]) || mxIsComplex(prhs[7]))
    mexErrMsgIdAndTxt("solver2:local_spherical_mpfr:size",
                      "m_values must be a real double array.");
  const int mode_count = static_cast<int>(mxGetNumberOfElements(prhs[7]));
  require_real_double(prhs[8], 1, "hankel_family");
  require_complex_double(prhs[9], 1, "q1_factor");
  require_complex_double(prhs[10], 1, "q2_factor");
  require_real_double(prhs[11], 1, "k");
  require_real_double(prhs[12], 1, "eta");
  require_real_double(prhs[13], 1, "precision_bits");
  if (order_count < 1 || mode_count < 1)
    mexErrMsgIdAndTxt("solver2:local_spherical_mpfr:size",
                      "N and m_values must be nonempty and valid.");

  const mwSize field_dimensions[2] = {target_count, 3};
  const mwSize modal_dimensions[2] = {static_cast<mwSize>(mode_count),
                                      static_cast<mwSize>(order_count)};
  for (int index = 0; index < 2; ++index)
    plhs[index] = mxCreateNumericArray(2, field_dimensions, mxDOUBLE_CLASS,
                                       mxCOMPLEX);
  for (int index = 2; index < 4; ++index)
    plhs[index] = mxCreateNumericArray(2, modal_dimensions, mxDOUBLE_CLASS,
                                       mxCOMPLEX);
  const double precision_bits = mxGetScalar(prhs[13]);
  const int component_count = static_cast<int>(
      (static_cast<long long>(precision_bits) + 52) / 53) + 1;
  PrecisionArrays first{};
  PrecisionArrays second{};
  if (nlhs >= 7) {
    first = precision_payload(static_cast<mwSize>(mode_count),
                              static_cast<mwSize>(order_count),
                              component_count, precision_bits);
    second = precision_payload(static_cast<mwSize>(mode_count),
                               static_cast<mwSize>(order_count),
                               component_count, precision_bits);
    plhs[5] = first.payload;
    plhs[6] = second.payload;
  }
  drd_local_spherical_scaled::electric_output = {};
  drd_local_spherical_scaled::magnetic_output = {};
  if (nlhs >= 9) {
    const auto ep = precision_payload(target_count,3,component_count,precision_bits);
    const auto hp = precision_payload(target_count,3,component_count,precision_bits);
    plhs[7]=ep.payload; plhs[8]=hp.payload;
    drd_local_spherical_scaled::electric_output={ep.real_limbs,ep.imag_limbs,ep.real_exponents,ep.imag_exponents};
    drd_local_spherical_scaled::magnetic_output={hp.real_limbs,hp.imag_limbs,hp.real_exponents,hp.imag_exponents};
  }
  try {
    drd_local_mpfr::Api api(text_value(prhs[14]));
    if (nlhs >= 5)
      plhs[4] = mxCreateLogicalScalar(api.thread_safe());
    const double *q1i = mxGetPi(prhs[9]);
    const double *q2i = mxGetPi(prhs[10]);
    drd_local_spherical_mpfr::solve(
        api, static_cast<mpfr_prec_t>(mxGetScalar(prhs[13])), order_count,
        mxGetPr(prhs[1]), mxGetPr(prhs[2]), mxGetPi(prhs[2]),
        mxGetPr(prhs[3]), mxGetPr(prhs[4]), source_count, mxGetPr(prhs[5]),
        target_count, mxGetPr(prhs[6]), mxGetPr(prhs[7]), mode_count,
        mxGetScalar(prhs[8]) == 2.0, mxGetPr(prhs[9])[0],
        q1i == nullptr ? 0.0 : q1i[0], mxGetPr(prhs[10])[0],
        q2i == nullptr ? 0.0 : q2i[0], mxGetScalar(prhs[11]),
        mxGetScalar(prhs[12]), mxGetPr(plhs[0]), mxGetPi(plhs[0]),
        mxGetPr(plhs[1]), mxGetPi(plhs[1]), mxGetPr(plhs[2]),
        mxGetPi(plhs[2]), mxGetPr(plhs[3]), mxGetPi(plhs[3]),
        first.real_limbs, first.real_exponents, first.imag_limbs,
        first.imag_exponents, second.real_limbs, second.real_exponents,
        second.imag_limbs, second.imag_exponents, threads);
    if(nlhs>=10) plhs[9]=mxCreateDoubleScalar(drd_local_spherical_scaled::last_openmp_threads_used);
    if(nlhs>=11) plhs[10]=local_native_worker_report(maximum_before);
  } catch (const std::exception &error) {
    mexErrMsgIdAndTxt("solver2:local_spherical_mpfr:runtime", "%s",
                      error.what());
  }
}
