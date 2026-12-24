#pragma once
#include "mex.h"
#include "../../+core/gaussian_precision_transport.hpp"
#include "../../+core/gaussian_openmp_runtime.hpp"
#include <cmath>

namespace drd_gaussian_mex {
inline void record_runtime(mxArray* p) {
  mxAddField(p,"observed_openmp_threads");
  mxSetField(p,0,"observed_openmp_threads",mxCreateDoubleScalar(drd_gaussian_runtime::observed_threads().load()));
  mxAddField(p,"openmp_enabled");
#ifdef _OPENMP
  mxSetField(p,0,"openmp_enabled",mxCreateLogicalScalar(true));
#else
  mxSetField(p,0,"openmp_enabled",mxCreateLogicalScalar(false));
#endif
}
inline const mxArray *field(const mxArray *p,const char *name) {
  return mxIsStruct(p) ? mxGetField(p,0,name) : nullptr;
}
inline drd_gaussian_transport::Input input(const mxArray *p,mwSize rows,mwSize columns=3) {
  drd_gaussian_transport::Input result;
  if(!p || mxIsEmpty(p)) return result;
  const mxArray *r=field(p,"real_components"), *i=field(p,"imag_components");
  const mxArray *n=field(p,"component_count");
  if(!r||!i||!n||!mxIsDouble(r)||!mxIsDouble(i)||mxIsComplex(r)||mxIsComplex(i)||mxIsSparse(r)||mxIsSparse(i))
    mexErrMsgIdAndTxt("gaussian_source:SourcePrecision","Invalid component payload.");
  const double count=mxGetScalar(n);
  if(!std::isfinite(count)||count<1||count!=std::floor(count)||count>100000)
    mexErrMsgIdAndTxt("gaussian_source:SourcePrecision","Invalid limb count.");
  result.limbs=static_cast<int>(count);
  if(mxGetNumberOfElements(r)!=rows*columns*result.limbs ||
     mxGetNumberOfElements(i)!=rows*columns*result.limbs)
    mexErrMsgIdAndTxt("gaussian_source:SourcePrecision","Invalid component size.");
  result.real=mxGetPr(r); result.imag=mxGetPr(i);
  for(mwSize k=0;k<rows*columns*result.limbs;++k)
    if(!std::isfinite(result.real[k])||!std::isfinite(result.imag[k]))
      mexErrMsgIdAndTxt("gaussian_source:SourcePrecision","Nonfinite component.");
  const char *names[2]={"real_exponent2","imag_exponent2"};
  for(int side=0;side<2;++side) {
    const mxArray *e=field(p,names[side]);
    if(!e) continue;
    const mwSize count=mxGetNumberOfElements(e);
    if(!mxIsDouble(e)||mxIsComplex(e)||mxIsSparse(e)||(count!=rows*columns && count!=rows*columns*result.limbs))
      mexErrMsgIdAndTxt("gaussian_source:SourcePrecision","Invalid exponent size/type.");
    const double *v=mxGetPr(e);
    for(mwSize k=0;k<count;++k)
      if(!std::isfinite(v[k])||v[k]!=std::floor(v[k])||std::fabs(v[k])>2147483000.0)
        mexErrMsgIdAndTxt("gaussian_source:SourcePrecision","Invalid binary exponent.");
    if(side==0) {
      result.real_exponent=v;
      result.real_exponent_stride=count==rows*columns ? 0 : rows*columns;
    } else {
      result.imag_exponent=v;
      result.imag_exponent_stride=count==rows*columns ? 0 : rows*columns;
    }
  }
  return result;
}
inline drd_gaussian_transport::Output output(mxArray *&p,mwSize rows,int limbs,mwSize columns=3) {
  const char *names[]={"real_components","imag_components","real_exponent2",
                      "imag_exponent2","component_count"};
  p=mxCreateStructMatrix(1,1,5,names);
  mwSize shape[]={rows,columns,static_cast<mwSize>(limbs)};
  drd_gaussian_transport::Output result;
  result.limbs=limbs;
  for(int side=0;side<4;++side) {
    mxArray *a=mxCreateNumericArray(3,shape,mxDOUBLE_CLASS,mxREAL);
    mxSetField(p,0,names[side],a);
    if(side==0) result.real=mxGetPr(a);
    if(side==1) result.imag=mxGetPr(a);
    if(side==2) result.real_exponent=mxGetPr(a);
    if(side==3) result.imag_exponent=mxGetPr(a);
  }
  mxSetField(p,0,"component_count",mxCreateDoubleScalar(limbs));
  return result;
}
}
