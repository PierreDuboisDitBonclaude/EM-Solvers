#include "../../../+core/green_modal_native_core.hpp"
#include "../../../+core/green_modal_compat_native.hpp"
#include "green_modal_qd_traits.hpp"
#include "../green_operator_mex.hpp"
#include "mex.h"

#include <string>
#include <vector>

namespace {

std::string text(const mxArray *value) {
  char *raw = mxArrayToString(value);
  std::string result(raw == nullptr ? "" : raw);
  mxFree(raw);
  return result;
}

mxArray *complex_matrix(mwSize rows) {
  return mxCreateDoubleMatrix(rows, 3, mxCOMPLEX);
}

void require_matrix(const mxArray *value, mwSize rows, mwSize columns,
                    const char *name) {
  if (!mxIsDouble(value) || mxGetM(value) != rows ||
      mxGetN(value) != columns)
    mexErrMsgIdAndTxt("solver2:green_modal_qd:size",
                     "%s has an invalid size.", name);
}

} // namespace

void mexFunction(int nlhs, mxArray *plhs[], int nrhs,
                 const mxArray *prhs[]) {
  if ((nrhs != 23 && nrhs != 25 && nrhs != 26 && nrhs != 27) || nlhs != 7)
    mexErrMsgIdAndTxt("solver2:green_modal_qd:usage",
                     "Invalid compiled Green call.");
  const mwSize source_count = mxGetM(prhs[0]);
  const mwSize target_count = mxGetM(prhs[4]);
  const bool spectrum=nrhs==26 && mxGetScalar(prhs[25])!=0;
  const mwSize output_count=spectrum?mxGetNumberOfElements(prhs[10]):target_count;
  if(spectrum && output_count==0) mexErrMsgIdAndTxt("green:Modes","Mode analysis requires a nonempty mode group.");
  require_matrix(prhs[0], source_count, 3, "source.xyz_m");
  require_matrix(prhs[1], source_count, 3, "source.J_Apm");
  require_matrix(prhs[4], target_count, 3, "target.xyz_m");
  require_matrix(prhs[5], target_count, 3, "target.normal_xyz");
  require_matrix(prhs[8], 1, 3, "axis_origin");
  require_matrix(prhs[9], 3, 3, "axis_rotation");
  if (mxGetNumberOfElements(prhs[2]) != source_count ||
      mxGetNumberOfElements(prhs[3]) != source_count ||
      mxGetNumberOfElements(prhs[6]) != target_count ||
      mxGetNumberOfElements(prhs[7]) != target_count)
    mexErrMsgIdAndTxt("solver2:green_modal_qd:size",
                     "Modal Ring vector sizes are inconsistent.");

  std::vector<double> zero_current(source_count * 3, 0.0);
  const double *current_imag = mxGetPi(prhs[1]);
  if (current_imag == nullptr)
    current_imag = zero_current.data();
  for (int index = 0; index < 3; ++index)
    plhs[index] = complex_matrix(output_count);
  std::vector<int> selected_modes;
  const std::string precision=text(prhs[20]);
  const int limbs=(precision=="fp64_scaled" || precision=="fp64_compat") ? 1 : (precision=="double_double" ? 2 : 4);
  auto input=drd_green_mex::input(prhs[22],source_count);
  auto parameters=drd_green_mex::parameters(nrhs>23?prhs[23]:nullptr,source_count,target_count);
  const bool direct=nrhs>24 && mxGetScalar(prhs[24])!=0;
  drd_green_transport::Output outputs[3];
  for(int f=0;f<3;++f) outputs[f]=drd_green_mex::output(plhs[4+f],output_count,limbs);
  const auto op=drd_green_mex::ring_operator(nrhs==27?prhs[26]:nullptr,plhs[5],outputs[0].limbs);
  try {
    drd_green_runtime::keep_openmp();
#define SOLVE(T) if(spectrum) T::analyse_modes(mxGetPr(prhs[0]),mxGetPr(prhs[1]),current_imag, \
        mxGetPr(prhs[2]),mxGetPr(prhs[3]),source_count,mxGetPr(prhs[8]),mxGetPr(prhs[9]), \
        mxGetPr(prhs[10]),mxGetNumberOfElements(prhs[10]),mxGetScalar(prhs[13]), \
        input,parameters,mxGetPr(plhs[0]),outputs[0],selected_modes); else T::solve( \
        mxGetPr(prhs[0]), mxGetPr(prhs[1]), current_imag, \
        mxGetPr(prhs[2]), mxGetPr(prhs[3]), source_count, \
        mxGetPr(prhs[4]), mxGetPr(prhs[5]), mxGetPr(prhs[6]), \
        mxGetPr(prhs[7]), target_count, mxGetPr(prhs[8]), \
        mxGetPr(prhs[9]), mxGetPr(prhs[10]), \
        mxGetNumberOfElements(prhs[10]), mxGetScalar(prhs[11]), \
        mxGetPr(prhs[12]), mxGetNumberOfElements(prhs[12]), \
        mxGetScalar(prhs[13]), mxGetScalar(prhs[14]), \
        mxGetScalar(prhs[15]), mxGetScalar(prhs[16]), \
        mxGetScalar(prhs[17]) != 0, mxGetScalar(prhs[18]) != 0, \
        mxGetScalar(prhs[19]) != 0, mxGetPr(plhs[0]), mxGetPi(plhs[0]), \
        mxGetPr(plhs[1]), mxGetPi(plhs[1]), mxGetPr(plhs[2]), \
        mxGetPi(plhs[2]), selected_modes, input, outputs, parameters, direct, op)
    using DD=drd_green_modal::Core<drd_green_modal::QdTraits<dd_real,2>>;
    using QD=drd_green_modal::Core<drd_green_modal::QdTraits<qd_real,4>>;
    using FP=drd_green_modal::Core<drd_green_modal::QdTraits<double,1>>;
    using Compat=drd_green_modal::Core<drd_green_modal::CompatTraits>;
    if(precision=="double_double") { SOLVE(DD); }
    else if(precision=="quad_double") { SOLVE(QD); }
    else if(precision=="fp64_scaled") { SOLVE(FP); }
    else if(precision=="fp64_compat") { SOLVE(Compat); }
    else throw std::runtime_error("Unknown modal precision.");
#undef SOLVE
    for(int f=0;f<3;++f) drd_green_mex::record_runtime(plhs[4+f]);
  } catch (const std::exception &error) {
    mexErrMsgIdAndTxt("solver2:green_modal_qd:runtime", "%s",
                     error.what());
  }
  plhs[3] = mxCreateDoubleMatrix(1, selected_modes.size(), mxREAL);
  double *output_modes = mxGetPr(plhs[3]);
  for (std::size_t index = 0; index < selected_modes.size(); ++index)
    output_modes[index] = static_cast<double>(selected_modes[index]);
}
