#include "mex.h"
#include "bor_closed_mpfr_core.hpp"
#include <string>
namespace{std::string text_value(const mxArray*v){char*r=mxArrayToString(v);std::string s(r?r:"");mxFree(r);return s;}}
void mexFunction(int nlhs,mxArray*plhs[],int nrhs,const mxArray*prhs[]){
 if(nrhs!=4||nlhs<2||nlhs>4||!mxIsDouble(prhs[0])||!mxIsDouble(prhs[1]))mexErrMsgIdAndTxt("solver2:bor_closed_mpfr:usage","Invalid BOR MPFR solve call.");
 const mwSize dims=mxGetNumberOfDimensions(prhs[0]);const mwSize*shape=mxGetDimensions(prhs[0]);
 if(dims<2||shape[0]!=shape[1])mexErrMsgIdAndTxt("solver2:bor_closed_mpfr:size","Z must be N-by-N-by-M.");
 const mwSize n=shape[0],modes=dims>=3?shape[2]:1;if(mxGetM(prhs[1])!=n||mxGetN(prhs[1])!=modes)mexErrMsgIdAndTxt("solver2:bor_closed_mpfr:size","V must be N-by-M.");
 const mwSize outshape[2]={n,modes};plhs[0]=mxCreateNumericArray(2,outshape,mxDOUBLE_CLASS,mxCOMPLEX);plhs[1]=mxCreateDoubleMatrix(modes,1,mxREAL);
 try{drd_bor_closed_mpfr::Api api(text_value(prhs[3]));if(nlhs>=3)plhs[2]=mxCreateLogicalScalar(api.thread_safe());
  int threads=drd_bor_closed_mpfr::solve(api,static_cast<mpfr_prec_t>(mxGetScalar(prhs[2])),mxGetPr(prhs[0]),mxGetPi(prhs[0]),mxGetPr(prhs[1]),mxGetPi(prhs[1]),n,modes,mxGetPr(plhs[0]),mxGetPi(plhs[0]),mxGetPr(plhs[1]));
  if(nlhs==4)plhs[3]=mxCreateDoubleScalar(threads);
 }catch(const std::exception&e){mexErrMsgIdAndTxt("solver2:bor_closed_mpfr:runtime","%s",e.what());}
}
