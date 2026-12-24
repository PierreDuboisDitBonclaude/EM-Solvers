#pragma once
// Tag 0 selects historical, unscaled binary64. Tags 1/2/4 remain scaled FP/DD/QD.
// This header is included after the shared scalar and complex template declarations.
template<> struct Expansion<0> { double limb[1]; long long exponent; };
template<> __device__ Expansion<0> expansion_zero<0>() { return {{0},0}; }
template<> __device__ Expansion<0> expansion_from_double<0>(double a) { return {{a},0}; }
template<> __device__ bool expansion_is_zero<0>(const Expansion<0>& a) { return a.limb[0]==0; }
template<> __device__ Expansion<0> expansion_add<0>(const Expansion<0>& a,const Expansion<0>& b) { return {{a.limb[0]+b.limb[0]},0}; }
template<> __device__ Expansion<0> expansion_negate<0>(Expansion<0> a) { return {{-a.limb[0]},0}; }
template<> __device__ Expansion<0> expansion_subtract<0>(const Expansion<0>& a,const Expansion<0>& b) { return {{a.limb[0]-b.limb[0]},0}; }
template<> __device__ Expansion<0> expansion_multiply<0>(const Expansion<0>& a,const Expansion<0>& b) { return {{a.limb[0]*b.limb[0]},0}; }
template<> __device__ Expansion<0> expansion_divide<0>(const Expansion<0>& a,const Expansion<0>& b) { return {{a.limb[0]/b.limb[0]},0}; }
template<> __device__ double expansion_to_double<0>(const Expansion<0>& a) { return a.limb[0]; }
template<> __device__ Expansion<0> expansion_sqrt<0>(const Expansion<0>& a) { return {{sqrt(a.limb[0])},0}; }
template<> __device__ Expansion<0> half_pi_expansion<0>() { return {{1.570796326794896619231321691639751442},0}; }
template<> __device__ void expansion_sincos<0>(const Expansion<0>& a,Expansion<0>& s,Expansion<0>& c) {
  s.exponent=0; c.exponent=0; sincos(a.limb[0],&s.limb[0],&c.limb[0]);
}
template<> __device__ void expansion_distill<0>(Expansion<0>&) {}
template<> __device__ void store_expansion<0>(
    const ExpansionComplex<0>& a,long long i,long long,double* vr,double* vi,
    double* pr,double* pi,double* er,double* ei) {
  vr[i]=a.real.limb[0]; vi[i]=a.imag.limb[0];
  pr[i]=a.real.limb[0]; pi[i]=a.imag.limb[0];
  if(er) er[i]=0; if(ei) ei[i]=0;
}
