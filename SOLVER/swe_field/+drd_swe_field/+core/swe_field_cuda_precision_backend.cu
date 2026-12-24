#include <cuda_runtime.h>
#include <math_constants.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#define DRD_OUTPUT_DEVICE __device__
#include "swe_field_output_core.hpp"

namespace {

template <int L> struct X { double v[L]; };
template <int L> struct S { X<L> m; long long e; };
template <int L> struct C { S<L> r; S<L> i; };

__device__ __forceinline__ void two_sum(double a, double b, double &s,
                                         double &error) {
  s = a + b;
  const double bv = s - a;
  const double av = s - bv;
  error = (a - av) + (b - bv);
}

__device__ __forceinline__ void two_product(double a, double b, double &p,
                                             double &error) {
  p = a * b;
  error = fma(a, b, -p);
}

template <int L> __device__ __forceinline__ X<L> xzero() {
  X<L> value;
#pragma unroll
  for (int i = 0; i < L; ++i) value.v[i] = 0.0;
  return value;
}

template <int L> __device__ __forceinline__ X<L> xfrom(double input) {
  X<L> value = xzero<L>();
  value.v[0] = input;
  return value;
}

template <int L> __device__ __forceinline__ void xadd_term(X<L> &value,
                                                            double term) {
#pragma unroll
  for (int i = 0; i < L; ++i) {
    double leading, trailing;
    two_sum(value.v[i], term, leading, trailing);
    value.v[i] = leading;
    term = trailing;
  }
}

template <int L> __device__ __forceinline__ X<L> xdistill(X<L> value) {
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
#pragma unroll
    for (int i = 0; i < L - 1; ++i) {
      double leading, trailing;
      two_sum(value.v[i], value.v[i + 1], leading, trailing);
      value.v[i] = leading;
      value.v[i + 1] = trailing;
    }
  }
  return value;
}

template <int L> __device__ __forceinline__ X<L> xadd(const X<L> &a,
                                                       const X<L> &b) {
  X<L> value = xzero<L>();
#pragma unroll
  for (int i = 0; i < L; ++i) xadd_term(value, a.v[i]);
#pragma unroll
  for (int i = 0; i < L; ++i) xadd_term(value, b.v[i]);
  return xdistill(value);
}

template <int L> __device__ __forceinline__ X<L> xneg(X<L> value) {
#pragma unroll
  for (int i = 0; i < L; ++i) value.v[i] = -value.v[i];
  return value;
}

template <int L> __device__ __forceinline__ X<L> xsub(const X<L> &a,
                                                       const X<L> &b) {
  return xadd(a, xneg(b));
}

template <int L> __device__ __forceinline__ X<L> xmul(const X<L> &a,
                                                       const X<L> &b) {
  X<L> value = xzero<L>();
#pragma unroll
  for (int i = 0; i < L; ++i) {
#pragma unroll
    for (int j = 0; j < L; ++j) {
      double product, residual;
      two_product(a.v[i], b.v[j], product, residual);
      xadd_term(value, product);
      xadd_term(value, residual);
    }
  }
  return xdistill(value);
}

template <int L> __device__ __forceinline__ X<L> xscale(const X<L> &a,
                                                         double factor) {
  return xmul(a, xfrom<L>(factor));
}

template <int L> __device__ __forceinline__ X<L> xscale2(X<L> value,
                                                          long long exponent) {
  if (exponent > 1023) {
    while (exponent > 1023) {
#pragma unroll
      for (int i = 0; i < L; ++i) value.v[i] = ldexp(value.v[i], 1023);
      exponent -= 1023;
    }
  } else if (exponent < -1022) {
    while (exponent < -1022) {
#pragma unroll
      for (int i = 0; i < L; ++i) value.v[i] = ldexp(value.v[i], -1022);
      exponent += 1022;
    }
  }
#pragma unroll
  for (int i = 0; i < L; ++i)
    value.v[i] = ldexp(value.v[i], static_cast<int>(exponent));
  return value;
}

template <int L> __device__ __forceinline__ X<L> xdiv(const X<L> &a,
                                                       const X<L> &b) {
  X<L> quotient = xzero<L>();
  X<L> residual = a;
#pragma unroll
  for (int iteration = 0; iteration < L; ++iteration) {
    const double term = residual.v[0] / b.v[0];
    xadd_term(quotient, term);
    residual = xsub(residual, xscale(b, term));
  }
  return xdistill(quotient);
}

template <int L> __device__ __forceinline__ double xvisible(const X<L> &a) {
  double value = 0.0;
#pragma unroll
  for (int i = 0; i < L; ++i) value += a.v[i];
  return value;
}

template <int L> __device__ __forceinline__ X<L> xsqrt(const X<L> &input) {
  if (input.v[0] == 0.0) return xzero<L>();
  X<L> value = xfrom<L>(sqrt(xvisible(input)));
#pragma unroll
  for (int iteration = 0; iteration < L + 2; ++iteration)
    value = xscale(xadd(value, xdiv(input, value)), 0.5);
  return value;
}

template <int L> __device__ __forceinline__ X<L> xpi() {
  const double components[4] = {
      3.141592653589793116e+00, 1.224646799147353207e-16,
      -2.994769809718339666e-33, 1.112454220863365282e-49};
  X<L> value = xzero<L>();
#pragma unroll
  for (int i = 0; i < L; ++i) value.v[i] = components[i];
  return value;
}

template <int L>
__device__ __forceinline__ void xsincos(const X<L> &angle, X<L> &sine,
                                        X<L> &cosine) {
  const X<L> half_pi = xscale(xpi<L>(), 0.5);
  const long long quadrant = llrint(xvisible(angle) / 1.57079632679489661923);
  const X<L> remainder = xsub(angle, xscale(half_pi, double(quadrant)));
  const X<L> square = xmul(remainder, remainder);
  X<L> sine_term = remainder;
  X<L> cosine_term = xfrom<L>(1.0);
  X<L> sine_value = sine_term;
  X<L> cosine_value = cosine_term;
  constexpr int iterations = 18 + 12 * L;
  for (int order = 1; order <= iterations; ++order) {
    sine_term = xneg(xdiv(xmul(sine_term, square),
        xfrom<L>(double((2 * order) * (2 * order + 1)))));
    cosine_term = xneg(xdiv(xmul(cosine_term, square),
        xfrom<L>(double((2 * order - 1) * (2 * order)))));
    sine_value = xadd(sine_value, sine_term);
    cosine_value = xadd(cosine_value, cosine_term);
  }
  const int reduced = int((quadrant % 4 + 4) % 4);
  if (reduced == 0) { sine = sine_value; cosine = cosine_value; }
  else if (reduced == 1) { sine = cosine_value; cosine = xneg(sine_value); }
  else if (reduced == 2) { sine = xneg(sine_value); cosine = xneg(cosine_value); }
  else { sine = xneg(cosine_value); cosine = sine_value; }
}

template <int L> __device__ __forceinline__ S<L> szero() {
  return {xzero<L>(), 0};
}

template <int L> __device__ __forceinline__ S<L> snormalize(X<L> m,
                                                             long long e) {
  double magnitude = fabs(xvisible(m));
  if (magnitude == 0.0) {
#pragma unroll
    for (int i = 0; i < L; ++i) magnitude = fmax(magnitude, fabs(m.v[i]));
  }
  if (magnitude == 0.0) return szero<L>();
  int shift = 0;
  frexp(magnitude, &shift);
  return {xscale2(m, -static_cast<long long>(shift)), e + shift};
}

template <int L> __device__ __forceinline__ S<L> sfromx(const X<L> &value) {
  return snormalize(value, 0);
}

template <int L> __device__ __forceinline__ bool siszero(const S<L> &value) {
  return value.m.v[0] == 0.0;
}

template <int L> __device__ __forceinline__ S<L> sadd(S<L> a, S<L> b) {
  if (siszero(a)) return b;
  if (siszero(b)) return a;
  if (a.e < b.e) { const S<L> temporary = a; a = b; b = temporary; }
  const long long difference = a.e - b.e;
  if (difference > 53 * L + 4) return a;
  return snormalize(xadd(a.m, xscale2(b.m, -difference)), a.e);
}

template <int L> __device__ __forceinline__ S<L> sneg(S<L> value) {
  value.m = xneg(value.m);
  return value;
}

template <int L> __device__ __forceinline__ S<L> ssub(const S<L> &a,
                                                       const S<L> &b) {
  return sadd(a, sneg(b));
}

template <int L> __device__ __forceinline__ S<L> smul(const S<L> &a,
                                                       const S<L> &b) {
  if (siszero(a) || siszero(b)) return szero<L>();
  return snormalize(xmul(a.m, b.m), a.e + b.e);
}

template <int L> __device__ __forceinline__ S<L> smulx(const S<L> &a,
                                                        const X<L> &b) {
  if (siszero(a) || b.v[0] == 0.0) return szero<L>();
  return snormalize(xmul(a.m, b), a.e);
}

template <int L> __device__ __forceinline__ S<L> sdiv(const S<L> &a,
                                                       const S<L> &b) {
  return snormalize(xdiv(a.m, b.m), a.e - b.e);
}

template <int L> __device__ __forceinline__ S<L> sdivx(const S<L> &a,
                                                        const X<L> &b) {
  return snormalize(xdiv(a.m, b), a.e);
}

template <int L> __device__ __forceinline__ double svisible(const S<L> &a) {
  if (siszero(a)) return 0.0;
  if (a.e > 1023) return copysign(CUDART_INF, xvisible(a.m));
  if (a.e < -1074) return copysign(0.0, xvisible(a.m));
  return ldexp(xvisible(a.m), int(a.e));
}

template <int L> __device__ __forceinline__ C<L> czero() {
  return {szero<L>(), szero<L>()};
}

template <int L> __device__ __forceinline__ C<L> cfromxy(const X<L> &r,
                                                          const X<L> &i) {
  return {sfromx(r), sfromx(i)};
}

template <int L> __device__ __forceinline__ C<L> cadd(const C<L> &a,
                                                       const C<L> &b) {
  return {sadd(a.r, b.r), sadd(a.i, b.i)};
}

template <int L> __device__ __forceinline__ C<L> cneg(C<L> value) {
  value.r = sneg(value.r); value.i = sneg(value.i); return value;
}

template <int L> __device__ __forceinline__ C<L> cmul(const C<L> &a,
                                                       const C<L> &b) {
  return {ssub(smul(a.r, b.r), smul(a.i, b.i)),
          sadd(smul(a.r, b.i), smul(a.i, b.r))};
}

template <int L> __device__ __forceinline__ C<L> cmuls(const C<L> &a,
                                                        const S<L> &b) {
  return {smul(a.r, b), smul(a.i, b)};
}

template <int L> __device__ __forceinline__ C<L> cmulx(const C<L> &a,
                                                        const X<L> &b) {
  return {smulx(a.r, b), smulx(a.i, b)};
}

template <int L> __device__ __forceinline__ C<L> cdivx(const C<L> &a,
                                                        const X<L> &b) {
  return {sdivx(a.r, b), sdivx(a.i, b)};
}

template <int L> __device__ __forceinline__ C<L> phase_minus_i(int power) {
  const int reduced = (power % 4 + 4) % 4;
  if (reduced == 0) return cfromxy(xfrom<L>(1), xzero<L>());
  if (reduced == 1) return cfromxy(xzero<L>(), xfrom<L>(-1));
  if (reduced == 2) return cfromxy(xfrom<L>(-1), xzero<L>());
  return cfromxy(xzero<L>(), xfrom<L>(1));
}

template <int L>
__device__ C<L> coefficient(std::size_t index, std::size_t value_count,
                            const double *q_real, const double *q_imag,
                            const double *q_real_limbs,
                            const long long *q_real_exponents,
                            const double *q_imag_limbs,
                            const long long *q_imag_exponents) {
  if (q_real_limbs == nullptr) {
    return cfromxy(xfrom<L>(q_real[index]),
                   xfrom<L>(q_imag == nullptr ? 0.0 : q_imag[index]));
  }
  C<L> value = czero<L>();
#pragma unroll
  for (int limb = 0; limb < L; ++limb) {
    const std::size_t slot = index + value_count * limb;
    X<L> real_component = xzero<L>();
    X<L> imag_component = xzero<L>();
    // Each wire limb is an independent scaled scalar, not an expansion slot.
    real_component.v[0] = q_real_limbs[slot];
    imag_component.v[0] = q_imag_limbs[slot];
    value.r = sadd(value.r, snormalize(real_component,
        q_real_exponents[slot]));
    value.i = sadd(value.i, snormalize(imag_component,
        q_imag_exponents[slot]));
  }
  return value;
}

template <int L>
__device__ S<L> physical_input(const double *buffer,long long point,long long count,int column) {
  S<L> value=szero<L>();
  const long long stride=count*40,index=point+count*column;
  for(int l=0;l<L;++l)
    value=sadd(value,snormalize(xfrom<L>(buffer[index+stride*(1+l)]),
        (long long)buffer[index+stride*(1+L+l)]));
  return value;
}
template <int L> __device__ X<L> real_argument(S<L> value) {
  X<L> result=xscale2(value.m,value.e);
  if(!isfinite(result.v[0]) || (!siszero(value) && result.v[0]==0.0)) return xfrom<L>(nan(""));
  return result;
}
template <int L> __device__ S<L> scaled_sqrt(S<L> value) {
  if(value.e%2!=0) { value.m=xscale(value.m,2.0); --value.e; }
  return snormalize(xsqrt(value.m),value.e/2);
}
template <int L>
__device__ void physics_values(const double *buffer,long long point,long long count,S<L> &k,S<L> &eta) {
  k=smulx(sdiv(physical_input<L>(buffer,point,count,20),physical_input<L>(buffer,point,count,21)),xscale(xpi<L>(),2.0));
  eta=scaled_sqrt(sdiv(physical_input<L>(buffer,point,count,22),physical_input<L>(buffer,point,count,23)));
  const int kmode=(int)buffer[point+26*count],emode=(int)buffer[point+27*count];
  if(kmode==1) k=physical_input<L>(buffer,point,count,24);
  if(kmode==2) k=sdiv(sfromx(xscale(xpi<L>(),2.0)),physical_input<L>(buffer,point,count,29));
  if(emode==1) eta=physical_input<L>(buffer,point,count,25);
  if(emode==2) eta=sdiv(sfromx(xfrom<L>(1.0)),physical_input<L>(buffer,point,count,28));
}

template <int L>
__device__ void generated_direction_core(double seed,int ts,int p,X<L> world[3]) {
  X<L> z=xfrom<L>(seed),one=xfrom<L>(1.0);
  for(int iteration=0;iteration<20;++iteration) {
    X<L> previous=one,pn=z;
    for(int n=2;n<=ts;++n) {
      const X<L> next=xdiv(xsub(xscale(xmul(z,pn),double(2*n-1)),xscale(previous,double(n-1))),xfrom<L>(double(n)));
      previous=pn;pn=next;
    }
    const X<L> derivative=xdiv(xscale(xsub(xmul(z,pn),previous),double(ts)),xsub(xmul(z,z),one));
    const X<L> next=xsub(z,xdiv(pn,derivative));
    bool same=true;for(int l=0;l<L;++l) same=same && next.v[l]==z.v[l];
    if(same) break;
    z=next;
  }
  const X<L> st=xsqrt(xsub(one,xmul(z,z)));
  const X<L> angle=xdiv(xscale(xpi<L>(),double(2*p)),xfrom<L>(double(2*ts-1)));
  X<L> sp,cp;xsincos(angle,sp,cp);
  world[0]=xmul(st,cp);world[1]=xmul(st,sp);world[2]=z;
}

template<int L> struct OutputArithmetic {
  using S=::S<L>;
  __device__ static S number(double x) { return sfromx(xfrom<L>(x)); }
  __device__ static S limb(double x,long long e) { return snormalize(xfrom<L>(x),e); }
  __device__ static S pi() { return sfromx(xpi<L>()); }
  __device__ static S add(S a,S b) { return sadd(a,b); }
  __device__ static S sub(S a,S b) { return ssub(a,b); }
  __device__ static S neg(S a) { return sneg(a); }
  __device__ static S mul(S a,S b) { return smul(a,b); }
  __device__ static S div(S a,S b) { return sdiv(a,b); }
  __device__ static S sqrt(S a) { return scaled_sqrt(a); }
  __device__ static bool zero(S a) { return siszero(a); }
  __device__ static bool sincos(S angle,S &s,S &c) {
    if(angle.e < -53*L || siszero(angle)) { s=angle;c=number(1);return true; }
    if(angle.e>41) return false;
    X<L> sine,cosine; xsincos(real_argument(angle),sine,cosine);
    s=sfromx(sine);c=sfromx(cosine);return true;
  }
  __device__ static void grid(double seed,int ts,int p,S out[3]) {
    X<L> direction[3];generated_direction_core<L>(seed,ts,p,direction);
    for(int c=0;c<3;++c) out[c]=sfromx(direction[c]);
  }
  __device__ static void store(S a,long long i,long long n,double *m,long long *e) {
    for(int l=0;l<L;++l) m[i+n*l]=a.m.v[l];
    e[i]=a.e;
  }
};

template <int L>
__device__ void geometry_values(const double *buffer,long long point,long long count,
    S<L> &r,X<L> &st,X<L> &ct,X<L> &sp,X<L> &cp) {
  r=physical_input<L>(buffer,point,count,0);
  const double mode=buffer[point+19*count];
  if(mode==0) return;
  S<L> world[3]={physical_input<L>(buffer,point,count,1),physical_input<L>(buffer,point,count,2),physical_input<L>(buffer,point,count,3)};
  if(mode==3) {
    X<L> generated[3];
    generated_direction_core<L>(buffer[point+3*count],int(buffer[point+2*count]),int(buffer[point+count]),generated);
    for(int j=0;j<3;++j) world[j]=sfromx(generated[j]);
  }
  S<L> local[3];
  for(int c=0;c<3;++c) {
    local[c]=szero<L>();
    for(int j=0;j<3;++j) {
      S<L> v=world[j];
      if(mode==1) v=ssub(v,physical_input<L>(buffer,point,count,(buffer[point+30*count]!=0?16:13)+j));
      local[c]=sadd(local[c],smul(v,physical_input<L>(buffer,point,count,4+j+3*c)));
    }
    if(mode==1 && buffer[point+30*count]==0) local[c]=ssub(local[c],physical_input<L>(buffer,point,count,16+c));
  }
  const S<L> xy=scaled_sqrt(sadd(smul(local[0],local[0]),smul(local[1],local[1])));
  r=scaled_sqrt(sadd(smul(xy,xy),smul(local[2],local[2])));
  if(siszero(r) || (mode==1 && ssub(r,physical_input<L>(buffer,point,count,31)).m.v[0]<0)) {
    r=sfromx(xfrom<L>(nan(""))); st=ct=sp=cp=xfrom<L>(nan("")); return;
  }
  st=real_argument(sdiv(xy,r)); ct=real_argument(sdiv(local[2],r));
  if(siszero(xy)) { cp=xfrom<L>(1.0); sp=xzero<L>(); }
  else { cp=real_argument(sdiv(local[0],xy)); sp=real_argument(sdiv(local[1],xy)); }
}

template <int L>
__global__ void radial_kernel(int N, long long point_count,
                              const double *radius, double wave_number,
                              S<L> *j_values, S<L> *y_values) {
  const long long point = blockIdx.x * blockDim.x + threadIdx.x;
  if (point >= point_count) return;
  const int highest = N + 1;
  const int stride = N + 2;
  S<L> *j = j_values + point * stride;
  S<L> *y = y_values + point * stride;
  S<L> r; X<L> st, ct, sp, cp;
  geometry_values<L>(radius,point,point_count,r,st,ct,sp,cp);
  S<L> k=sfromx(xfrom<L>(wave_number)),eta=sfromx(xfrom<L>(1.0));
  physics_values<L>(radius,point,point_count,k,eta);
  const X<L> argument=real_argument(smul(k,r));
  if(!isfinite(argument.v[0])) return;
  X<L> sine, cosine;
  xsincos(argument, sine, cosine);
  const X<L> argument_squared = xmul(argument, argument);
  const S<L> j_zero = sfromx(xdiv(sine, argument));
  j[0] = j_zero;
  y[0] = sfromx(xscale(xdiv(cosine, argument), -1));
  j[1] = sfromx(xsub(xdiv(sine, argument_squared), xdiv(cosine, argument)));
  y[1] = sfromx(xsub(xscale(xdiv(cosine, argument_squared), -1),
                       xdiv(sine, argument)));
  if (xvisible(argument) > double(N) + 20.0) {
    for (int n = 1; n < highest; ++n) {
      const X<L> factor = xdiv(xfrom<L>(2 * n + 1), argument);
      j[n + 1] = ssub(smulx(j[n], factor), j[n - 1]);
    }
  } else {
    const int limit_a = highest + 32;
    const int limit_b = highest + int(1.5 * sqrt(double(N + 1)) + 16.0);
    const int limit = limit_a > limit_b ? limit_a : limit_b;
    S<L> next = szero<L>();
    S<L> current = sfromx(xfrom<L>(1));
    for (int n = limit; n >= 1; --n) {
      const X<L> factor = xdiv(xfrom<L>(2 * n + 1), argument);
      const S<L> previous = ssub(smulx(current, factor), next);
      if (n - 1 <= highest) j[n - 1] = previous;
      next = current;
      current = previous;
    }
    const S<L> normalization = sdiv(j_zero, j[0]);
    for (int n = 0; n <= highest; ++n) j[n] = smul(j[n], normalization);
  }
  for (int n = 1; n < highest; ++n) {
    const X<L> factor = xdiv(xfrom<L>(2 * n + 1), argument);
    y[n + 1] = ssub(smulx(y[n], factor), y[n - 1]);
  }
}

template <int L>
__device__ __forceinline__ void radial_pair(int n, bool farfield,
    const X<L> &far_scale, const S<L> *j, const S<L> *y,
    C<L> &radial, C<L> &radial_two) {
  if (farfield) {
    radial = cmulx(phase_minus_i<L>(n + 1), far_scale);
    radial_two = cmulx(phase_minus_i<L>(n), far_scale);
    return;
  }
  radial = {j[n], y[n]};
  const C<L> lower{j[n - 1], y[n - 1]};
  const C<L> upper{j[n + 1], y[n + 1]};
  radial_two = cdivx(cadd(cmulx(lower, xfrom<L>(n + 1)),
                           cneg(cmulx(upper, xfrom<L>(n)))),
                       xfrom<L>(2 * n + 1));
}

template <int L>
__device__ __forceinline__ X<L> alpha_value(int n, int m) {
  X<L> denominator = xsqrt(xmul(xscale(xpi<L>(), 2.0),
                                  xmul(xfrom<L>(n), xfrom<L>(n + 1))));
  X<L> alpha = xdiv(xfrom<L>(1.0), denominator);
  if (m > 0 && (m & 1)) alpha = xneg(alpha);
  return alpha;
}

template <int L>
__device__ void add_mode(C<L> total[6], int N, int n, int m,
    int row, const S<L> &p, const S<L> &d, const S<L> &v,
    const X<L> &argument, const C<L> &phase, const X<L> &far_scale,
    const S<L> *j, const S<L> *y, bool farfield,
    const double *q_real, const double *q_imag,
    const double *q_real_limbs, const long long *q_real_exponents,
    const double *q_imag_limbs, const long long *q_imag_exponents) {
  const int mode_count = 2 * N + 1;
  const std::size_t mode = row + std::size_t(mode_count) * (n - 1);
  const std::size_t q_index = 2 * mode;
  const std::size_t value_count = std::size_t(2) * mode_count * N;
  const C<L> q1 = coefficient<L>(q_index, value_count, q_real, q_imag,
      q_real_limbs, q_real_exponents, q_imag_limbs, q_imag_exponents);
  const C<L> q2 = coefficient<L>(q_index + 1, value_count, q_real, q_imag,
      q_real_limbs, q_real_exponents, q_imag_limbs, q_imag_exponents);
  const C<L> p_phase = cmuls(phase, p);
  const C<L> d_phase = cmuls(phase, d);
  const C<L> v_phase = cmul(cmuls(phase, v),
      cfromxy(xzero<L>(), xfrom<L>(m)));
  C<L> r1, r2;
  radial_pair(n, farfield, far_scale, j, y, r1, r2);
  const X<L> alpha = alpha_value<L>(n, m);
  if (!farfield) {
    const X<L> beta = xdiv(xmul(xfrom<L>(n), xfrom<L>(n + 1)), argument);
    total[0] = cadd(total[0], cmulx(cmul(cmul(r1, p_phase), q2),
                                      xmul(alpha, beta)));
    total[3] = cadd(total[3], cmulx(cmul(cmul(r1, p_phase), q1),
                                      xmul(alpha, beta)));
  }
  const C<L> e_theta = cadd(cmul(cmul(r1, v_phase), q1),
                              cmul(cmul(r2, d_phase), q2));
  const C<L> e_phi = cadd(cneg(cmul(cmul(r1, d_phase), q1)),
                            cmul(cmul(r2, v_phase), q2));
  const C<L> h_theta = cadd(cmul(cmul(r1, v_phase), q2),
                              cmul(cmul(r2, d_phase), q1));
  const C<L> h_phi = cadd(cneg(cmul(cmul(r1, d_phase), q2)),
                            cmul(cmul(r2, v_phase), q1));
  total[1] = cadd(total[1], cmulx(e_theta, alpha));
  total[2] = cadd(total[2], cmulx(e_phi, alpha));
  total[4] = cadd(total[4], cmulx(h_theta, alpha));
  total[5] = cadd(total[5], cmulx(h_phi, alpha));
}

template <int L>
__device__ __forceinline__ void store_value(const C<L> &value,
    long long point, int component, long long point_count,
    double *visible_real, double *visible_imag,
    double *components_real, double *components_imag,
    long long *exponent_real, long long *exponent_imag) {
  const long long output = point + point_count * component;
  visible_real[output] = svisible(value.r);
  visible_imag[output] = svisible(value.i);
  exponent_real[output] = value.r.e;
  exponent_imag[output] = value.i.e;
#pragma unroll
  for (int limb = 0; limb < L; ++limb) {
    const long long slot = point + point_count * (component + 3 * limb);
    components_real[slot] = value.r.m.v[limb];
    components_imag[slot] = value.i.m.v[limb];
  }
}

template <int L>
__global__ void synthesis_kernel(int N, long long point_count,
    const double *q_real, const double *q_imag,
    const double *q_real_limbs, const long long *q_real_exponents,
    const double *q_imag_limbs, const long long *q_imag_exponents,
    const double *radius, const double *theta, const double *phi,
    double wave_number, double eta_admit, bool farfield,
    const S<L> *j_values, const S<L> *y_values,
    double *e_real, double *e_imag, double *h_real, double *h_imag,
    double *e_real_components, double *e_imag_components,
    double *h_real_components, double *h_imag_components,
    long long *e_real_exponents, long long *e_imag_exponents,
    long long *h_real_exponents, long long *h_imag_exponents) {
  const long long point = blockIdx.x * blockDim.x + threadIdx.x;
  if (point >= point_count) return;
  S<L> k=sfromx(xfrom<L>(wave_number));
  S<L> eta=sfromx(xfrom<L>(eta_admit));
  physics_values<L>(radius,point,point_count,k,eta);
  S<L> r;
  const X<L> theta_value = xfrom<L>(theta[point]);
  const X<L> phi_value = xfrom<L>(phi[point]);
  X<L> sine_theta, cosine_theta, sine_phi, cosine_phi;
  xsincos(theta_value, sine_theta, cosine_theta);
  xsincos(phi_value, sine_phi, cosine_phi);
  geometry_values<L>(radius,point,point_count,r,sine_theta,cosine_theta,sine_phi,cosine_phi);
  const X<L> argument = farfield ? xfrom<L>(1.0) : real_argument(smul(k,r));
  const X<L> far_scale = xsqrt(xscale(xpi<L>(), 4.0));
  const int stride = N + 2;
  const S<L> *j = farfield ? nullptr : j_values + point * stride;
  const S<L> *y = farfield ? nullptr : y_values + point * stride;
  C<L> total[6];
#pragma unroll
  for (int i = 0; i < 6; ++i) total[i] = czero<L>();
  S<L> diagonal_p = sfromx(xdiv(xfrom<L>(1.0), xsqrt(xfrom<L>(2.0))));
  S<L> diagonal_d = szero<L>();
  for (int absolute_m = 0; absolute_m <= N; ++absolute_m) {
    S<L> previous_p = diagonal_p;
    S<L> previous_d = diagonal_d;
    auto process_degree = [&](int n, const S<L> &p, const S<L> &d) {
      S<L> v = szero<L>();
      if (fabs(xvisible(sine_theta)) > 1e-12)
        v = sdivx(p, sine_theta);
      else if (absolute_m == 1)
        v = xvisible(cosine_theta) >= 0.0 ? d : sneg(d);
      const int sign_count = absolute_m == 0 ? 1 : 2;
      for (int sign_index = 0; sign_index < sign_count; ++sign_index) {
        const int m = sign_index == 0 ? absolute_m : -absolute_m;
        C<L> phase = cfromxy(xfrom<L>(1.0),xzero<L>());
        C<L> base = cfromxy(cosine_phi,m < 0 ? xneg(sine_phi) : sine_phi);
        int power = abs(m);
        while (power > 0) {
          if (power & 1) phase = cmul(phase,base);
          base = cmul(base,base); power >>= 1;
        }
        add_mode(total, N, n, m, m + N, p, d, v, argument, phase,
            far_scale, j, y, farfield, q_real, q_imag, q_real_limbs,
            q_real_exponents, q_imag_limbs, q_imag_exponents);
      }
    };
    if (absolute_m >= 1) process_degree(absolute_m, previous_p, previous_d);
    if (absolute_m < N) {
      const X<L> factor = xsqrt(xfrom<L>(2 * absolute_m + 3));
      S<L> current_p = smulx(previous_p, xmul(factor, cosine_theta));
      S<L> current_d = smulx(sadd(smulx(previous_p, xneg(sine_theta)),
                                    smulx(previous_d, cosine_theta)), factor);
      process_degree(absolute_m + 1, current_p, current_d);
      for (int n = absolute_m + 2; n <= N; ++n) {
        const X<L> nn = xfrom<L>(n);
        const X<L> mm = xfrom<L>(absolute_m);
        const X<L> nn2 = xmul(nn, nn);
        const X<L> mm2 = xmul(mm, mm);
        const X<L> a = xsqrt(xdiv(xsub(xscale(nn2, 4.0), xfrom<L>(1.0)),
                                      xsub(nn2, mm2)));
        const X<L> nm1 = xfrom<L>(n - 1);
        const X<L> b = xsqrt(xdiv(xmul(xfrom<L>(2 * n + 1),
            xsub(xmul(nm1, nm1), mm2)),
            xmul(xfrom<L>(2 * n - 3), xsub(nn2, mm2))));
        const S<L> next_p = ssub(smulx(current_p, xmul(a, cosine_theta)),
                                   smulx(previous_p, b));
        const S<L> next_d = ssub(smulx(sadd(
            smulx(current_p, xneg(sine_theta)),
            smulx(current_d, cosine_theta)), a), smulx(previous_d, b));
        previous_p = current_p;
        previous_d = current_d;
        current_p = next_p;
        current_d = next_d;
        process_degree(n, current_p, current_d);
      }
    }
    if (absolute_m < N) {
      const int next_m = absolute_m + 1;
      const X<L> factor = xsqrt(xdiv(xfrom<L>(2 * next_m + 1),
                                       xfrom<L>(2 * next_m)));
      const S<L> next_p = smulx(diagonal_p, xmul(factor, sine_theta));
      const S<L> next_d = smulx(sadd(smulx(diagonal_p, cosine_theta),
                                       smulx(diagonal_d, sine_theta)), factor);
      diagonal_p = next_p;
      diagonal_d = next_d;
    }
  }
  const S<L> sqrt_eta=scaled_sqrt(eta);
  const S<L> electric_scale=sdiv(k,sqrt_eta);
  const C<L> magnetic_scale={szero<L>(),sneg(smul(k,sqrt_eta))};
  for (int component = 0; component < 3; ++component) {
    total[component] = {smul(total[component].r,electric_scale),smul(total[component].i,electric_scale)};
    total[component + 3] = cmul(total[component + 3], magnetic_scale);
  }
  const X<L> sin_cos = xmul(sine_theta, cosine_phi);
  const X<L> cos_cos = xmul(cosine_theta, cosine_phi);
  const X<L> sin_sin = xmul(sine_theta, sine_phi);
  const X<L> cos_sin = xmul(cosine_theta, sine_phi);
  C<L> electric[3], magnetic[3];
  electric[0] = cadd(cadd(cmulx(total[0], sin_cos),
                            cmulx(total[1], cos_cos)),
                      cmulx(total[2], xneg(sine_phi)));
  electric[1] = cadd(cadd(cmulx(total[0], sin_sin),
                            cmulx(total[1], cos_sin)),
                      cmulx(total[2], cosine_phi));
  electric[2] = cadd(cmulx(total[0], cosine_theta),
                       cmulx(total[1], xneg(sine_theta)));
  magnetic[0] = cadd(cadd(cmulx(total[3], sin_cos),
                            cmulx(total[4], cos_cos)),
                      cmulx(total[5], xneg(sine_phi)));
  magnetic[1] = cadd(cadd(cmulx(total[3], sin_sin),
                            cmulx(total[4], cos_sin)),
                      cmulx(total[5], cosine_phi));
  magnetic[2] = cadd(cmulx(total[3], cosine_theta),
                       cmulx(total[4], xneg(sine_theta)));
  for (int component = 0; component < 3; ++component) {
    store_value(electric[component], point, component, point_count,
        e_real, e_imag, e_real_components, e_imag_components,
        e_real_exponents, e_imag_exponents);
    store_value(magnetic[component], point, component, point_count,
        h_real, h_imag, h_real_components, h_imag_components,
        h_real_exponents, h_imag_exponents);
  }
}

template <class T> struct DeviceBuffer {
  T *data = nullptr;
  ~DeviceBuffer() { if (data != nullptr) cudaFree(data); }
  bool allocate(std::size_t count) {
    return cudaMalloc(reinterpret_cast<void **>(&data), count * sizeof(T)) ==
           cudaSuccess;
  }
};

void set_error(char *message, int capacity, const char *text) {
  if (message == nullptr || capacity <= 0) return;
  std::snprintf(message, std::size_t(capacity), "%s", text);
}

template <class T>
bool copy_input(DeviceBuffer<T> &target, const T *source, std::size_t count) {
  return target.allocate(count) && cudaMemcpy(target.data, source,
      count * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess;
}

template <int L>
int run_precision(int N, long long point_count,
    const double *q_real, const double *q_imag,
    const double *q_real_limbs, const long long *q_real_exponents,
    const double *q_imag_limbs, const long long *q_imag_exponents,
    const double *radius, const double *theta, const double *phi,
    double wave_number, double eta_admit, bool farfield,
    double *e_real, double *e_imag, double *h_real, double *h_imag,
    double *e_real_components, double *e_imag_components,
    double *h_real_components, double *h_imag_components,
    long long *e_real_exponents, long long *e_imag_exponents,
    long long *h_real_exponents, long long *h_imag_exponents,
    double *timing, char *error, int error_capacity) {
  const std::size_t points = std::size_t(point_count);
  const std::size_t q_count = std::size_t(2) * (2 * N + 1) * N;
  const std::size_t vector_count = points * 3;
  const std::size_t component_count = vector_count * L;
  DeviceBuffer<double> d_qr, d_qi, d_radius, d_theta, d_phi;
  DeviceBuffer<double> d_qrl, d_qil;
  DeviceBuffer<long long> d_qre, d_qie;
  DeviceBuffer<double> d_er, d_ei, d_hr, d_hi;
  DeviceBuffer<double> d_erc, d_eic, d_hrc, d_hic;
  DeviceBuffer<long long> d_ere, d_eie, d_hre, d_hie;
  DeviceBuffer<S<L>> d_j, d_y;
  if (!copy_input(d_qr, q_real, q_count) ||
      !copy_input(d_qi, q_imag, q_count) ||
      !copy_input(d_radius, radius, points*40*(1+2*L)) ||
      !copy_input(d_theta, theta, points) ||
      !copy_input(d_phi, phi, points) ||
      !d_er.allocate(vector_count) || !d_ei.allocate(vector_count) ||
      !d_hr.allocate(vector_count) || !d_hi.allocate(vector_count) ||
      !d_erc.allocate(component_count) || !d_eic.allocate(component_count) ||
      !d_hrc.allocate(component_count) || !d_hic.allocate(component_count) ||
      !d_ere.allocate(vector_count) || !d_eie.allocate(vector_count) ||
      !d_hre.allocate(vector_count) || !d_hie.allocate(vector_count)) {
    set_error(error, error_capacity, "CUDA allocation or input copy failed.");
    return 2;
  }
  if (q_real_limbs != nullptr &&
      (!copy_input(d_qrl, q_real_limbs, q_count * L) ||
       !copy_input(d_qil, q_imag_limbs, q_count * L) ||
       !copy_input(d_qre, q_real_exponents, q_count * L) ||
       !copy_input(d_qie, q_imag_exponents, q_count * L))) {
    set_error(error, error_capacity, "CUDA precision-payload copy failed.");
    return 3;
  }
  if (!farfield && (!d_j.allocate(points * (N + 2)) ||
                    !d_y.allocate(points * (N + 2)))) {
    set_error(error, error_capacity, "CUDA radial workspace allocation failed.");
    return 4;
  }
  cudaEvent_t start, stop;
  cudaEventCreate(&start); cudaEventCreate(&stop); cudaEventRecord(start);
  const int threads = 128;
  const int blocks = int((point_count + threads - 1) / threads);
  if (!farfield)
    radial_kernel<L><<<blocks, threads>>>(N, point_count, d_radius.data,
        wave_number, d_j.data, d_y.data);
  synthesis_kernel<L><<<blocks, threads>>>(N, point_count, d_qr.data,
      d_qi.data, d_qrl.data, d_qre.data, d_qil.data, d_qie.data,
      d_radius.data, d_theta.data, d_phi.data, wave_number, eta_admit,
      farfield, d_j.data, d_y.data, d_er.data, d_ei.data, d_hr.data,
      d_hi.data, d_erc.data, d_eic.data, d_hrc.data, d_hic.data,
      d_ere.data, d_eie.data, d_hre.data, d_hie.data);
  cudaEventRecord(stop); cudaEventSynchronize(stop);
  float milliseconds = 0.0f;
  cudaEventElapsedTime(&milliseconds, start, stop);
  cudaEventDestroy(start); cudaEventDestroy(stop);
  const cudaError_t launch_status = cudaGetLastError();
  if (launch_status != cudaSuccess) {
    set_error(error, error_capacity, cudaGetErrorString(launch_status));
    return 5;
  }
#define COPY_OUT(host, device, count) \
  if (cudaMemcpy(host, device.data, (count) * sizeof(*(host)), \
                 cudaMemcpyDeviceToHost) != cudaSuccess) { \
    set_error(error, error_capacity, "CUDA output copy failed."); return 6; }
  COPY_OUT(e_real, d_er, vector_count);
  COPY_OUT(e_imag, d_ei, vector_count);
  COPY_OUT(h_real, d_hr, vector_count);
  COPY_OUT(h_imag, d_hi, vector_count);
  COPY_OUT(e_real_components, d_erc, component_count);
  COPY_OUT(e_imag_components, d_eic, component_count);
  COPY_OUT(h_real_components, d_hrc, component_count);
  COPY_OUT(h_imag_components, d_hic, component_count);
  COPY_OUT(e_real_exponents, d_ere, vector_count);
  COPY_OUT(e_imag_exponents, d_eie, vector_count);
  COPY_OUT(h_real_exponents, d_hre, vector_count);
  COPY_OUT(h_imag_exponents, d_hie, vector_count);
#undef COPY_OUT
  timing[0] = double(milliseconds) * 1e-3;
  timing[1] = double(point_count);
  timing[2] = double(N);
  return 0;
}

template<int L> __global__ void output_kernel(const double *data,long long count,
    drd_swe_output::Config cfg,double *parts,long long *exponents,int *failed) {
  const long long p=static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;
  if(p<count && !drd_swe_output::point_core<OutputArithmetic<L>>(
       data,p,count,cfg,parts,exponents)) atomicExch(failed,1);
}
template<int L> int run_output(long long count,const double *data,
    drd_swe_output::Config cfg,double *parts,long long *exponents,char *error,int capacity) {
  DeviceBuffer<double> input,output;
  DeviceBuffer<long long> powers;
  DeviceBuffer<int> failed;
  const int zero=0;
  const std::size_t values=std::size_t(count)*18;
  if(!copy_input(input,data,std::size_t(count)*drd_swe_output::COLUMNS*2*cfg.wire_limbs) ||
     !output.allocate(values*L) || !powers.allocate(values) || !copy_input(failed,&zero,1)) {
    set_error(error,capacity,"CUDA output-core allocation failed."); return 1;
  }
  output_kernel<L><<<int((count+63)/64),64>>>(input.data,count,cfg,output.data,powers.data,failed.data);
  cudaError_t status=cudaGetLastError();
  if(status==cudaSuccess) status=cudaDeviceSynchronize();
  if(status!=cudaSuccess) { set_error(error,capacity,cudaGetErrorString(status));return 2; }
  int invalid=0;
  if(cudaMemcpy(&invalid,failed.data,sizeof(int),cudaMemcpyDeviceToHost)!=cudaSuccess ||
     cudaMemcpy(parts,output.data,values*L*sizeof(double),cudaMemcpyDeviceToHost)!=cudaSuccess ||
     cudaMemcpy(exponents,powers.data,values*sizeof(long long),cudaMemcpyDeviceToHost)!=cudaSuccess) {
    set_error(error,capacity,"CUDA output-core copy failed.");return 3;
  }
  if(invalid) { set_error(error,capacity,"Invalid direction, normal or phase (supported |phase| < 2^41).");return 4; }
  return 0;
}

}  // namespace

#ifdef _WIN32
#define DRD_EXPORT extern "C" __declspec(dllexport)
#else
#define DRD_EXPORT extern "C"
#endif

DRD_EXPORT int swe_field_cuda_output_v1(int precision,long long count,const double *data,
    drd_swe_output::Config cfg,double *parts,long long *exponents,char *error,int capacity) {
  if(count<1 || cfg.wire_limbs<1) return 1;
  if(precision==1) return run_output<1>(count,data,cfg,parts,exponents,error,capacity);
  if(precision==2) return run_output<2>(count,data,cfg,parts,exponents,error,capacity);
  if(precision==4) return run_output<4>(count,data,cfg,parts,exponents,error,capacity);
  set_error(error,capacity,"Unknown CUDA output precision.");return 1;
}

DRD_EXPORT int swe_field_cuda_precision_transport_v3(int precision, int order_N,
    long long point_count, const double *q_real, const double *q_imag,
    const double *q_real_limbs, const long long *q_real_exponents,
    const double *q_imag_limbs, const long long *q_imag_exponents,
    const double *radius, const double *theta, const double *phi,
    double wave_number, double eta_admit, int farfield,
    double *e_real, double *e_imag, double *h_real, double *h_imag,
    double *e_real_components, double *e_imag_components,
    double *h_real_components, double *h_imag_components,
    long long *e_real_exponents, long long *e_imag_exponents,
    long long *h_real_exponents, long long *h_imag_exponents,
    double *timing, char *error, int error_capacity) {
  if (order_N < 1 || point_count < 1 || wave_number <= 0 || eta_admit <= 0) {
    set_error(error, error_capacity, "Invalid SWE field input.");
    return 1;
  }
  if (precision == 1)
    return run_precision<1>(order_N, point_count, q_real, q_imag,
        q_real_limbs, q_real_exponents, q_imag_limbs, q_imag_exponents,
        radius, theta, phi, wave_number, eta_admit, farfield != 0,
        e_real, e_imag, h_real, h_imag, e_real_components,
        e_imag_components, h_real_components, h_imag_components,
        e_real_exponents, e_imag_exponents, h_real_exponents,
        h_imag_exponents, timing, error, error_capacity);
  if (precision == 2)
    return run_precision<2>(order_N, point_count, q_real, q_imag,
        q_real_limbs, q_real_exponents, q_imag_limbs, q_imag_exponents,
        radius, theta, phi, wave_number, eta_admit, farfield != 0,
        e_real, e_imag, h_real, h_imag, e_real_components,
        e_imag_components, h_real_components, h_imag_components,
        e_real_exponents, e_imag_exponents, h_real_exponents,
        h_imag_exponents, timing, error, error_capacity);
  if (precision == 4)
    return run_precision<4>(order_N, point_count, q_real, q_imag,
        q_real_limbs, q_real_exponents, q_imag_limbs, q_imag_exponents,
        radius, theta, phi, wave_number, eta_admit, farfield != 0,
        e_real, e_imag, h_real, h_imag, e_real_components,
        e_imag_components, h_real_components, h_imag_components,
        e_real_exponents, e_imag_exponents, h_real_exponents,
        h_imag_exponents, timing, error, error_capacity);
  set_error(error, error_capacity, "Unknown SWE field CUDA precision.");
  return 7;
}
