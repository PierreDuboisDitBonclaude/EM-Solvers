#pragma once
#include "mex.h"
#include "../../+core/green_precision_transport.hpp"
#include "../../+core/green_openmp_runtime.hpp"
#include <cmath>

namespace drd_green_mex {
inline void record_runtime(mxArray* p) {
  mxAddField(p,"observed_openmp_threads");
  mxSetField(p,0,"observed_openmp_threads",mxCreateDoubleScalar(drd_green_runtime::observed_threads().load()));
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
inline drd_green_transport::Input input(const mxArray *p,mwSize rows,mwSize columns=3) {
  drd_green_transport::Input result;
  if(!p || mxIsEmpty(p)) return result;
  const mxArray *r=field(p,"real_components"), *i=field(p,"imag_components");
  const mxArray *n=field(p,"component_count");
  if(!r||!i||!n||!mxIsDouble(r)||!mxIsDouble(i)||mxIsComplex(r)||mxIsComplex(i)||mxIsSparse(r)||mxIsSparse(i))
    mexErrMsgIdAndTxt("green_surface_transfer:SourcePrecision","Invalid component payload.");
  const double count=mxGetScalar(n);
  if(!std::isfinite(count)||count<1||count!=std::floor(count)||count>100000)
    mexErrMsgIdAndTxt("green_surface_transfer:SourcePrecision","Invalid limb count.");
  result.limbs=static_cast<int>(count);
  if(mxGetNumberOfElements(r)!=rows*columns*result.limbs ||
     mxGetNumberOfElements(i)!=rows*columns*result.limbs)
    mexErrMsgIdAndTxt("green_surface_transfer:SourcePrecision","Invalid component size.");
  result.real=mxGetPr(r); result.imag=mxGetPr(i);
  for(mwSize k=0;k<rows*columns*result.limbs;++k)
    if(!std::isfinite(result.real[k])||!std::isfinite(result.imag[k]))
      mexErrMsgIdAndTxt("green_surface_transfer:SourcePrecision","Nonfinite component.");
  const char *names[2]={"real_exponent2","imag_exponent2"};
  for(int side=0;side<2;++side) {
    const mxArray *e=field(p,names[side]);
    if(!e) continue;
    const mwSize count=mxGetNumberOfElements(e);
    if(!mxIsDouble(e)||mxIsComplex(e)||mxIsSparse(e)||(count!=rows*columns && count!=rows*columns*result.limbs))
      mexErrMsgIdAndTxt("green_surface_transfer:SourcePrecision","Invalid exponent size/type.");
    const double *v=mxGetPr(e);
    for(mwSize k=0;k<count;++k)
      if(!std::isfinite(v[k])||v[k]!=std::floor(v[k])||std::fabs(v[k])>2147483000.0)
        mexErrMsgIdAndTxt("green_surface_transfer:SourcePrecision","Invalid binary exponent.");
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
inline drd_green_transport::Parameters parameters(const mxArray* p,mwSize ns,mwSize nt) {
  drd_green_transport::Parameters v;
  if(!p) return v;
  v.source_xyz=input(field(p,"source_xyz"),ns);
  v.target_xyz=input(field(p,"target_xyz"),nt);
  v.normal=input(field(p,"normal"),nt);
  v.source_weight=input(field(p,"source_weight"),ns,1);
  v.target_weight=input(field(p,"target_weight"),nt,1);
  v.origin=input(field(p,"origin"),1);
  v.rotation=input(field(p,"rotation"),3);
  v.frequency=input(field(p,"frequency"),1,1);
  v.wave_number=input(field(p,"wave_number"),1,1);
  v.permeability=input(field(p,"permeability"),1,1);
  return v;
}
inline drd_green_transport::Output output(mxArray *&p,mwSize rows,int limbs) {
  const char *names[]={"real_components","imag_components","real_exponent2",
                      "imag_exponent2","component_count"};
  p=mxCreateStructMatrix(1,1,5,names);
  mwSize shape[]={rows,3,static_cast<mwSize>(limbs)};
  drd_green_transport::Output result;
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
