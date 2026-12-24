#pragma once

#ifndef DRD_OUTPUT_DEVICE
#define DRD_OUTPUT_DEVICE
#endif

namespace drd_swe_output {
// Columns of the retained input buffer: E/H, frame, physics, target.
enum { ER=0, EI=3, HR=6, HI=9, ROT=12, ORIGIN=21, CENTER=24,
       REFERENCE=27, K=30, F=31, SPEED=32, LAMBDA=33, RADIUS=34,
       DIRECTION=35, NORMAL=38, COLUMNS=41 };
struct Config { int operation, global_center, k_mode, ts, ps, wire_limbs; };

template<class A> struct Complex { typename A::S real, imag; };
template<class A> DRD_OUTPUT_DEVICE Complex<A> add(Complex<A> a,Complex<A> b) {
  return {A::add(a.real,b.real),A::add(a.imag,b.imag)};
}
template<class A> DRD_OUTPUT_DEVICE Complex<A> scale(Complex<A> a,typename A::S b) {
  return {A::mul(a.real,b),A::mul(a.imag,b)};
}
template<class A> DRD_OUTPUT_DEVICE Complex<A> multiply(Complex<A> a,Complex<A> b) {
  return {A::sub(A::mul(a.real,b.real),A::mul(a.imag,b.imag)),
          A::add(A::mul(a.real,b.imag),A::mul(a.imag,b.real))};
}
template<class A> DRD_OUTPUT_DEVICE typename A::S input(
    const double *data,long long point,long long count,int column,int limbs) {
  auto value=A::number(0);
  const long long stride=count*COLUMNS,index=point+count*column;
  for(int l=0;l<limbs;++l)
    value=A::add(value,A::limb(data[index+stride*l],
        static_cast<long long>(data[index+stride*(limbs+l)])));
  return value;
}

// Same physical output equations for native OpenMP and CUDA. Arithmetic stays
// scaled in A, including frame rotation, phase, normalization and J=2*n cross H.
template<class A> DRD_OUTPUT_DEVICE bool point_core(
    const double *data,long long point,long long count,Config cfg,
    double *parts,long long *exponents) {
  using S=typename A::S;
  using C=Complex<A>;
  S rotation[9],center[3],reference[3];
  for(int i=0;i<9;++i) rotation[i]=input<A>(data,point,count,ROT+i,cfg.wire_limbs);
  for(int c=0;c<3;++c) {
    center[c]=input<A>(data,point,count,cfg.global_center?CENTER+c:ORIGIN+c,cfg.wire_limbs);
    if(!cfg.global_center) for(int j=0;j<3;++j)
      center[c]=A::add(center[c],A::mul(rotation[c+3*j],input<A>(data,point,count,CENTER+j,cfg.wire_limbs)));
    reference[c]=input<A>(data,point,count,REFERENCE+c,cfg.wire_limbs);
  }
  C electric[3],magnetic[3],current[3];
  for(int c=0;c<3;++c) {
    electric[c]=magnetic[c]=current[c]={A::number(0),A::number(0)};
    for(int j=0;j<3;++j) {
      const C e={input<A>(data,point,count,ER+j,cfg.wire_limbs),
                 A::neg(input<A>(data,point,count,EI+j,cfg.wire_limbs))};
      const C h={input<A>(data,point,count,HR+j,cfg.wire_limbs),
                 A::neg(input<A>(data,point,count,HI+j,cfg.wire_limbs))};
      electric[c]=add<A>(electric[c],scale<A>(e,rotation[c+3*j]));
      magnetic[c]=add<A>(magnetic[c],scale<A>(h,rotation[c+3*j]));
    }
  }
  if(cfg.operation>=2) {
    S k=input<A>(data,point,count,K,cfg.wire_limbs);
    const S two_pi=A::mul(A::number(2),A::pi());
    if(cfg.k_mode==0) k=A::div(A::mul(two_pi,input<A>(data,point,count,F,cfg.wire_limbs)),input<A>(data,point,count,SPEED,cfg.wire_limbs));
    if(cfg.k_mode==2) k=A::div(two_pi,input<A>(data,point,count,LAMBDA,cfg.wire_limbs));
    S direction[3];
    if(cfg.operation==4)
      A::grid(data[point+count*DIRECTION],cfg.ts,int(point%cfg.ps),direction);
    else {
      S norm=A::number(0);
      for(int c=0;c<3;++c) {
        direction[c]=input<A>(data,point,count,DIRECTION+c,cfg.wire_limbs);
        norm=A::add(norm,A::mul(direction[c],direction[c]));
      }
      if(A::zero(norm)) return false;
      norm=A::sqrt(norm);
      for(int c=0;c<3;++c) direction[c]=A::div(direction[c],norm);
    }
    S phase=A::number(0);
    for(int c=0;c<3;++c) phase=A::add(phase,A::mul(direction[c],A::sub(center[c],reference[c])));
    C factor;
    if(!A::sincos(A::mul(k,phase),factor.imag,factor.real)) return false;
    const S normalization=A::mul(k,A::sqrt(A::mul(A::number(4),A::pi())));
    factor=scale<A>(factor,A::div(A::number(1),normalization));
    if(cfg.operation==3) {
      const S radius=input<A>(data,point,count,RADIUS,cfg.wire_limbs);
      if(A::zero(radius)) return false;
      C propagation;
      if(!A::sincos(A::neg(A::mul(k,radius)),propagation.imag,propagation.real)) return false;
      factor=multiply<A>(factor,scale<A>(propagation,A::div(A::number(1),radius)));
    }
    for(int c=0;c<3;++c) {
      electric[c]=multiply<A>(electric[c],factor);
      magnetic[c]=multiply<A>(magnetic[c],factor);
    }
  }
  if(cfg.operation==1) {
    S normal[3],norm=A::number(0);
    for(int c=0;c<3;++c) {
      normal[c]=input<A>(data,point,count,NORMAL+c,cfg.wire_limbs);
      norm=A::add(norm,A::mul(normal[c],normal[c]));
    }
    if(A::zero(norm)) return false;
    norm=A::sqrt(norm);
    for(int c=0;c<3;++c) normal[c]=A::div(normal[c],norm);
    for(int c=0;c<3;++c) {
      const int a=(c+1)%3,b=(c+2)%3;
      current[c]=scale<A>(add<A>(scale<A>(magnetic[b],normal[a]),
                     scale<A>(magnetic[a],A::neg(normal[b]))),A::number(2));
    }
  }
  for(int c=0;c<3;++c) {
    const C values[3]={electric[c],magnetic[c],current[c]};
    for(int f=0;f<3;++f) {
      A::store(values[f].real,point+count*(6*f+c),count*18,parts,exponents);
      A::store(values[f].imag,point+count*(6*f+c+3),count*18,parts,exponents);
    }
  }
  return true;
}
} // namespace drd_swe_output
