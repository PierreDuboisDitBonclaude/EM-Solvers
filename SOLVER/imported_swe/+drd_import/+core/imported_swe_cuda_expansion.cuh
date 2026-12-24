#pragma once
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>

namespace drd_swe_cuda {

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
  while (exponent > 1023) {
#pragma unroll
    for (int i = 0; i < L; ++i) value.v[i] = ldexp(value.v[i], 1023);
    exponent -= 1023;
  }
  while (exponent < -1022) {
#pragma unroll
    for (int i = 0; i < L; ++i) value.v[i] = ldexp(value.v[i], -1022);
    exponent += 1022;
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
  value.r = sneg(value.r);
  value.i = sneg(value.i);
  return value;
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

template <int L> __device__ __forceinline__ C<L> cpow(C<L> base,
                                                       int exponent) {
  if (exponent < 0) {
    base.i = sneg(base.i);
    exponent = -exponent;
  }
  C<L> value = cfromxy(xfrom<L>(1.0), xzero<L>());
  while (exponent > 0) {
    if (exponent & 1) value = cmul(value, base);
    base = cmul(base, base);
    exponent >>= 1;
  }
  return value;
}

}  // namespace drd_swe_cuda
