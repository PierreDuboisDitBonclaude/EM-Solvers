#pragma once
#include "mex.h"
#include "swe_field_output_core.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace drd_swe_output {
inline const mxArray *required(const mxArray *s,const char *key) {
  const mxArray *v=mxIsStruct(s)?mxGetField(s,0,key):nullptr;
  if(!v) throw std::runtime_error(std::string("Missing retained output input: ")+key);
  return v;
}
inline long long exponent(const mxArray *e,std::size_t i) {
  return mxIsInt64(e)?static_cast<const std::int64_t*>(mxGetData(e))[i]:
      static_cast<long long>(mxGetPr(e)[i]);
}
struct Payload {
  const mxArray *m,*e; std::size_t count; int limbs; bool per_limb;
  Payload(const mxArray *p,bool imaginary=false) {
    m=required(p,imaginary?"imag_components":"real_components");
    e=required(p,imaginary?"imag_exponent2":"real_exponent2");
    limbs=int(mxGetScalar(required(p,"component_count")));
    if(limbs<1 || !mxIsDouble(m) || mxIsComplex(m) ||
       (!mxIsInt64(e) && !mxIsDouble(e)) || mxGetNumberOfElements(m)%limbs)
      throw std::runtime_error("Invalid output precision payload.");
    count=mxGetNumberOfElements(m)/limbs;
    per_limb=mxGetNumberOfElements(e)==mxGetNumberOfElements(m);
    if(!per_limb && mxGetNumberOfElements(e)!=count)
      throw std::runtime_error("Invalid retained output exponent shape.");
  }
};
struct Job {
  Config cfg; long long count; int limbs,threads;
  std::vector<double> input,parts;
  std::vector<long long> exponents;
  struct Column { Payload payload; int output,width; bool constant;
    Column(const mxArray*p,int o,int w,bool c,bool imag=false):payload(p,imag),output(o),width(w),constant(c){} };
  Job(const mxArray *e,const mxArray *h,const mxArray *meta,int selected,int workers):limbs(selected),threads(workers) {
    count=static_cast<long long>(Payload(e).count/3);
    if(count<1 || Payload(e).count!=std::size_t(3*count) || Payload(h).count!=std::size_t(3*count))
      throw std::runtime_error("Invalid retained field dimensions.");
    cfg.operation=int(mxGetScalar(required(meta,"operation")));
    cfg.global_center=int(mxGetScalar(required(meta,"global_center")));
    const mxArray *km=mxGetField(meta,0,"k_mode");
    cfg.k_mode=km?int(mxGetScalar(km)):(mxGetScalar(required(meta,"derive_k"))!=0?0:1);
    cfg.ts=cfg.ps=0; cfg.wire_limbs=limbs;
    std::vector<Column> columns;
    columns.emplace_back(e,ER,3,false); columns.emplace_back(e,EI,3,false,true);
    columns.emplace_back(h,HR,3,false); columns.emplace_back(h,HI,3,false,true);
    const char *keys[]={"rotation","origin","center","reference","k","f","c"};
    const int slots[]={ROT,ORIGIN,CENTER,REFERENCE,K,F,SPEED}, widths[]={9,3,3,3,1,1,1};
    for(int i=0;i<7;++i) columns.emplace_back(required(meta,keys[i]),slots[i],widths[i],true);
    if(cfg.k_mode==2) columns.emplace_back(required(meta,"lambda"),LAMBDA,1,true);
    if(cfg.operation==2 || cfg.operation==3) columns.emplace_back(required(meta,"direction"),DIRECTION,3,false);
    if(cfg.operation==3) columns.emplace_back(required(meta,"radius"),RADIUS,1,true);
    if(cfg.operation==1) columns.emplace_back(required(meta,"normal"),NORMAL,3,false);
    for(const auto &c:columns) {
      if(c.payload.count!=std::size_t(c.width*(c.constant?1:count)))
        throw std::runtime_error("Output physical input size mismatch.");
      cfg.wire_limbs=std::max(cfg.wire_limbs,c.payload.limbs);
    }
    const std::size_t stride=std::size_t(count)*COLUMNS;
    input.assign(stride*2*cfg.wire_limbs,0);
    for(const auto &c:columns) for(int l=0;l<c.payload.limbs;++l)
      for(int j=0;j<c.width;++j) for(long long p=0;p<count;++p) {
        const std::size_t source=c.constant?j:p+count*j;
        const std::size_t limb=source+c.payload.count*l,index=p+count*(c.output+j);
        const double value=mxGetPr(c.payload.m)[limb];
        const long long power=exponent(c.payload.e,c.payload.per_limb?limb:source);
        if(!std::isfinite(value) || power < -(1LL<<30) || power > (1LL<<30))
          throw std::runtime_error("Retained output input exceeds the supported exponent range.");
        input[index+stride*l]=value;
        input[index+stride*(cfg.wire_limbs+l)]=double(power);
      }
    if(cfg.operation==4) {
      cfg.ts=int(mxGetScalar(required(meta,"ts"))); cfg.ps=int(mxGetScalar(required(meta,"ps")));
      const mxArray *mu=required(meta,"mu");
      if(cfg.ts<1 || cfg.ps!=2*cfg.ts-1 || count!=static_cast<long long>(cfg.ts)*cfg.ps ||
          mxGetNumberOfElements(mu)!=std::size_t(cfg.ts)) throw std::runtime_error("Invalid output sphere grid.");
      for(long long p=0;p<count;++p) input[p+count*DIRECTION]=mxGetPr(mu)[p/cfg.ps];
    }
    parts.assign(std::size_t(count)*18*limbs,0); exponents.assign(std::size_t(count)*18,0);
  }
  void outputs(mxArray **out) const {
    for(double value:parts) if(!std::isfinite(value)) throw std::runtime_error("Nonfinite retained output component.");
    const char *keys[]={"real_components","imag_components","real_exponent2","imag_exponent2","component_count","precision","frame","format_id"};
    const char *precision=limbs==1?"fp64_scaled":limbs==2?"double_double":"quad_double";
    const mwSize dims[]={mwSize(count),3,mwSize(limbs)};
    for(int f=0;f<3;++f) {
      out[f]=mxCreateStructMatrix(1,1,8,keys);
      for(int part=0;part<2;++part) {
        mxArray *m=mxCreateNumericArray(3,dims,mxDOUBLE_CLASS,mxREAL);
        mxArray *e=mxCreateNumericMatrix(mwSize(count),3,mxINT64_CLASS,mxREAL);
        for(int l=0;l<limbs;++l) std::copy_n(parts.data()+count*(6*f+3*part+18*l),count*3,mxGetPr(m)+count*3*l);
        std::copy_n(exponents.data()+count*(6*f+3*part),count*3,static_cast<std::int64_t*>(mxGetData(e)));
        mxSetField(out[f],0,keys[part],m); mxSetField(out[f],0,keys[2+part],e);
      }
      mxSetField(out[f],0,"component_count",mxCreateDoubleScalar(limbs));
      mxSetField(out[f],0,"precision",mxCreateString(precision));
      mxSetField(out[f],0,"frame",mxCreateString("global_output"));
      mxSetField(out[f],0,"format_id",mxCreateString("drd_scaled_complex_expansion_v1"));
    }
  }
};
} // namespace drd_swe_output
