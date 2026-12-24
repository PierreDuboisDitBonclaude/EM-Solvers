#pragma once
#include "mex.h"
#include "swe_field_mpfr_core.hpp"

namespace drd_swe_field_mpfr {
using R = drd_mpfr::Real;
using C = drd_swe_field_qd::Complex<R>;

inline const mxArray *required(const mxArray *s, const char *name) {
  const mxArray *v = mxGetField(s,0,name);
  if (!v) throw std::runtime_error(std::string("Missing output input: ")+name);
  return v;
}
inline long long exponent_at(const mxArray *e, std::size_t index) {
  return mxIsInt64(e) ? static_cast<const std::int64_t *>(mxGetData(e))[index]
                     : static_cast<long long>(mxGetPr(e)[index]);
}
inline R input_real(const mxArray *p, std::size_t index, bool imaginary=false) {
  const mxArray *m = required(p,imaginary ? "imag_components" : "real_components");
  const mxArray *e = required(p,imaginary ? "imag_exponent2" : "real_exponent2");
  const int limbs = static_cast<int>(mxGetScalar(required(p,"component_count")));
  const std::size_t count = mxGetNumberOfElements(m)/limbs;
  if (index>=count) throw std::runtime_error("Physical input size mismatch.");
  R value(0);
  const bool per_limb = mxGetNumberOfElements(e)==mxGetNumberOfElements(m);
  for(int l=0;l<limbs;++l) {
    const std::size_t slot=index+count*l;
    value=value+R(mxGetPr(m)[slot]).scaled(static_cast<long>(exponent_at(e,per_limb?slot:index)));
  }
  return value;
}
inline R named_real(const mxArray *m,const char *name,std::size_t index=0) {
  return input_real(required(m,name),index);
}
inline C cmul(C a,C b) { return drd_swe_field_qd::complex_multiply(a,b); }
inline C cadd(C a,C b) { return {a.real+b.real,a.imag+b.imag}; }
inline C cscale(C a,R b) { return {a.real*b,a.imag*b}; }

inline mxArray *output_payload(std::size_t count,int limbs) {
  const char *names[]={"real_components","imag_components","real_exponent2","imag_exponent2",
      "component_count","precision","frame","format_id"};
  mxArray *p=mxCreateStructMatrix(1,1,8,names);
  const mwSize dims[]={static_cast<mwSize>(count),3,static_cast<mwSize>(limbs)};
  mxSetField(p,0,"real_components",mxCreateNumericArray(3,dims,mxDOUBLE_CLASS,mxREAL));
  mxSetField(p,0,"imag_components",mxCreateNumericArray(3,dims,mxDOUBLE_CLASS,mxREAL));
  mxSetField(p,0,"real_exponent2",mxCreateNumericArray(3,dims,mxINT64_CLASS,mxREAL));
  mxSetField(p,0,"imag_exponent2",mxCreateNumericArray(3,dims,mxINT64_CLASS,mxREAL));
  mxSetField(p,0,"component_count",mxCreateDoubleScalar(limbs));
  mxSetField(p,0,"precision",mxCreateString("mpfr"));
  mxSetField(p,0,"frame",mxCreateString("global_output"));
  mxSetField(p,0,"format_id",mxCreateString("drd_scaled_complex_expansion_v1"));
  return p;
}
inline void export_value(mxArray *p,std::size_t index,std::size_t count,C v) {
  using namespace drd_swe_field_qd;
  store_scaled_value(Scaled<R>(v.real),index,count,
      mxGetPr(mxGetField(p,0,"real_components")),
      static_cast<std::int64_t *>(mxGetData(mxGetField(p,0,"real_exponent2"))));
  store_scaled_value(Scaled<R>(v.imag),index,count,
      mxGetPr(mxGetField(p,0,"imag_components")),
      static_cast<std::int64_t *>(mxGetData(mxGetField(p,0,"imag_exponent2"))));
}

// Global convention, rotation, propagation phase and surface current remain MPFR.
inline void output_core(const mxArray *e,const mxArray *h,const mxArray *meta,
                        mxArray *out[3]) {
  const int limbs=drd_swe_field_qd::LimbInput<R>::count();
  const std::size_t count=mxGetNumberOfElements(required(e,"real_components"))/(3*limbs);
  for(int f=0;f<3;++f) out[f]=output_payload(count,limbs);
  const int operation=static_cast<int>(mxGetScalar(required(meta,"operation")));
  R rotation[9],center[3],reference[3];
  for(int j=0;j<9;++j) rotation[j]=named_real(meta,"rotation",j);
  const bool global_center=mxGetScalar(required(meta,"global_center"))!=0;
  for(int c=0;c<3;++c) {
    center[c]=named_real(meta,"origin",c);
    if(global_center) center[c]=named_real(meta,"center",c);
    else for(int j=0;j<3;++j)
      center[c]=center[c]+named_real(meta,"center",j)*rotation[c+3*j];
    reference[c]=named_real(meta,"reference",c);
  }
  R k=named_real(meta,"k");
  if(mxGetScalar(required(meta,"derive_k"))!=0)
    k=R(2)*drd_mpfr::pi()*named_real(meta,"f")/named_real(meta,"c");
  const mxArray *kmode=mxGetField(meta,0,"k_mode");
  if(kmode && mxGetScalar(kmode)==2) k=R(2)*drd_mpfr::pi()/named_real(meta,"lambda");
  const R normalization=sqrt(R(4)*drd_mpfr::pi())*k;
  for(std::size_t point=0;point<count;++point) {
    C electric[3],magnetic[3],current[3];
    for(int c=0;c<3;++c) {
      electric[c]={R(0),R(0)}; magnetic[c]={R(0),R(0)};
      for(int j=0;j<3;++j) {
        const std::size_t index=point+count*j;
        electric[c]=cadd(electric[c],cscale({input_real(e,index),-input_real(e,index,true)},rotation[c+3*j]));
        magnetic[c]=cadd(magnetic[c],cscale({input_real(h,index),-input_real(h,index,true)},rotation[c+3*j]));
      }
    }
    if(operation>=2) {
      R direction[3];
      if(operation==4) {
        const int ps=static_cast<int>(mxGetScalar(required(meta,"ps")));
        const int ts=static_cast<int>(mxGetScalar(required(meta,"ts")));
        const double *seeds=mxGetPr(required(meta,"mu"));
        drd_swe_field_qd::generated_direction_core(seeds[point/ps],ts,static_cast<int>(point%ps),direction);
      } else {
        R norm(0);
        for(int c=0;c<3;++c) { direction[c]=named_real(meta,"direction",point+count*c); norm=norm+direction[c]*direction[c]; }
        norm=sqrt(norm);
        if(norm==R(0)) throw std::runtime_error("A field direction is zero.");
        for(int c=0;c<3;++c) direction[c]=direction[c]/norm;
      }
      R phase(0);
      for(int c=0;c<3;++c) phase=phase+direction[c]*(center[c]-reference[c]);
      phase=phase*k;
      C factor{cos(phase)/normalization,sin(phase)/normalization};
      if(operation==3) {
        const R radius=named_real(meta,"radius");
        const R angle=-k*radius;
        factor=cmul(factor,{cos(angle)/radius,sin(angle)/radius});
      }
      for(int c=0;c<3;++c) { electric[c]=cmul(electric[c],factor); magnetic[c]=cmul(magnetic[c],factor); }
    }
    if(operation==1) {
      R normal[3],norm(0);
      for(int c=0;c<3;++c) { normal[c]=named_real(meta,"normal",point+count*c); norm=norm+normal[c]*normal[c]; }
      norm=sqrt(norm);
      if(norm==R(0)) throw std::runtime_error("A surface normal is zero.");
      for(int c=0;c<3;++c) normal[c]=normal[c]/norm;
      for(int c=0;c<3;++c) {
        const int a=(c+1)%3,b=(c+2)%3;
        current[c]=cscale(cadd(cscale(magnetic[b],normal[a]),cscale(magnetic[a],-normal[b])),R(2));
      }
    }
    for(int c=0;c<3;++c) {
      const std::size_t index=point+count*c;
      export_value(out[0],index,count*3,electric[c]);
      export_value(out[1],index,count*3,magnetic[c]);
      export_value(out[2],index,count*3,current[c]);
    }
  }
}
} // namespace drd_swe_field_mpfr
