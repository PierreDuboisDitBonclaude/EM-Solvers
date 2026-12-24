#include "mex.h"
#include "bor_closed_precision_lu.hpp"

#include <string>

namespace {
std::string text_value(const mxArray *value){
  char *raw=mxArrayToString(value); std::string result(raw?raw:""); mxFree(raw);
  return result;
}
}

void mexFunction(int nlhs,mxArray *plhs[],int nrhs,const mxArray *prhs[]){
  if(nrhs!=3||(nlhs!=4&&nlhs!=5)||!mxIsDouble(prhs[0])||!mxIsDouble(prhs[1]))
    mexErrMsgIdAndTxt("solver2:bor_closed_qd:usage","Invalid BOR DD/QD solve call.");
  const mwSize dimensions=mxGetNumberOfDimensions(prhs[0]);
  const mwSize *shape=mxGetDimensions(prhs[0]);
  if(dimensions<2||shape[0]!=shape[1])
    mexErrMsgIdAndTxt("solver2:bor_closed_qd:size","Z must be N-by-N-by-M.");
  const mwSize n=shape[0];
  const mwSize modes=dimensions>=3?shape[2]:1;
  if(mxGetM(prhs[1])!=n||mxGetN(prhs[1])!=modes)
    mexErrMsgIdAndTxt("solver2:bor_closed_qd:size","V must be N-by-M.");
  const std::string precision=text_value(prhs[2]);
  const int limbs=precision=="double_double"?2:precision=="quad_double"?4:0;
  if(limbs==0) mexErrMsgIdAndTxt("solver2:bor_closed_qd:precision","Unknown precision.");
  const mwSize output_shape[2]={n,modes};
  const mwSize component_shape[3]={n,modes,static_cast<mwSize>(limbs)};
  plhs[0]=mxCreateNumericArray(2,output_shape,mxDOUBLE_CLASS,mxCOMPLEX);
  plhs[1]=mxCreateNumericArray(3,component_shape,mxDOUBLE_CLASS,mxREAL);
  plhs[2]=mxCreateNumericArray(3,component_shape,mxDOUBLE_CLASS,mxREAL);
  plhs[3]=mxCreateDoubleMatrix(modes,1,mxREAL);
  try {
  int threads=1;
  if(precision=="double_double")
    threads=drd_bor_closed_lu::solve<dd_real>(mxGetPr(prhs[0]),mxGetPi(prhs[0]),
      mxGetPr(prhs[1]),mxGetPi(prhs[1]),n,modes,mxGetPr(plhs[0]),
      mxGetPi(plhs[0]),mxGetPr(plhs[1]),mxGetPr(plhs[2]),mxGetPr(plhs[3]));
  else
    threads=drd_bor_closed_lu::solve<qd_real>(mxGetPr(prhs[0]),mxGetPi(prhs[0]),
      mxGetPr(prhs[1]),mxGetPi(prhs[1]),n,modes,mxGetPr(plhs[0]),
      mxGetPi(plhs[0]),mxGetPr(plhs[1]),mxGetPr(plhs[2]),mxGetPr(plhs[3]));
  if(nlhs==5)plhs[4]=mxCreateDoubleScalar(threads);
  } catch(const std::exception &error) {
    mexErrMsgIdAndTxt("solver2:bor_closed_qd:runtime","%s",error.what());
  }
}
