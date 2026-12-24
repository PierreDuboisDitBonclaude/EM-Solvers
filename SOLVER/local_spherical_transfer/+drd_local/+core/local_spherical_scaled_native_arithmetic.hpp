#pragma once
#include <qd/dd_real.h>
#include <qd/qd_real.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace drd_local_spherical_scaled {
template <class R> struct Ops;

template <> struct Ops<double> {
  static double pi() { return std::acos(-1.0); }
  static double value(double a) { return a; }
  static int bits() { return 53; }
  static void worker_cleanup() {}
  template<class T> static long long exponent2(const T &a) { int e=0; std::frexp(value(a),&e); return e; }
  static double scale2(double a, long long exponent) {
    return std::ldexp(a, static_cast<int>(exponent));
  }
};

template <> struct Ops<dd_real> {
  static dd_real pi() { return dd_real::_pi; }
  static double value(const dd_real &a) { return to_double(a); }
  static int bits() { return 106; }
  static void worker_cleanup() {}
  template<class T> static long long exponent2(const T &a) { int e=0; std::frexp(value(a),&e); return e; }
  static dd_real scale2(const dd_real &a, long long exponent) {
    auto result = a;
    while (exponent > 1023) { result = result * std::ldexp(1.0,1023); exponent -= 1023;
      if (!std::isfinite(to_double(result))) return result; }
    while (exponent < -1022) { result = result * std::ldexp(1.0,-1022); exponent += 1022;
      if (result == 0.0) return result; }
    return result * std::ldexp(1.0, static_cast<int>(exponent));
  }
};

template <> struct Ops<qd_real> {
  static qd_real pi() { return qd_real::_pi; }
  static double value(const qd_real &a) { return to_double(a); }
  static int bits() { return 212; }
  static void worker_cleanup() {}
  template<class T> static long long exponent2(const T &a) { int e=0; std::frexp(value(a),&e); return e; }
  static qd_real scale2(const qd_real &a, long long exponent) {
    auto result = a;
    while (exponent > 1023) { result = result * std::ldexp(1.0,1023); exponent -= 1023; }
    while (exponent < -1022) { result = result * std::ldexp(1.0,-1022); exponent += 1022; }
    return result * std::ldexp(1.0, static_cast<int>(exponent));
  }
};

template <class R> struct LimbAccess;

template <> struct LimbAccess<double> {
  static int count() { return 1; }
  static void store(double value, long long exponent,
                    std::size_t output_index, std::size_t,
                    double *limbs, std::int64_t *exponents) {
    if (limbs == nullptr || exponents == nullptr)
      return;
    limbs[output_index] = value;
    exponents[output_index] = static_cast<std::int64_t>(exponent);
  }
};

template <> struct LimbAccess<dd_real> {
  static int count() { return 2; }
  static void store(const dd_real &value, long long exponent,
                    std::size_t output_index, std::size_t value_count,
                    double *limbs, std::int64_t *exponents) {
    for (int limb = 0; limb < count(); ++limb) {
      const std::size_t index = output_index +
          value_count * static_cast<std::size_t>(limb);
      limbs[index] = value.x[limb];
      exponents[index] = static_cast<std::int64_t>(exponent);
    }
  }
};

template <> struct LimbAccess<qd_real> {
  static int count() { return 4; }
  static void store(const qd_real &value, long long exponent,
                    std::size_t output_index, std::size_t value_count,
                    double *limbs, std::int64_t *exponents) {
    for (int limb = 0; limb < count(); ++limb) {
      const std::size_t index = output_index +
          value_count * static_cast<std::size_t>(limb);
      limbs[index] = value.x[limb];
      exponents[index] = static_cast<std::int64_t>(exponent);
    }
  }
};

template <class R> struct Complex {
  R real;
  R imag;
};

template <class R> Complex<R> add(Complex<R> a, Complex<R> b) {
  return {a.real + b.real, a.imag + b.imag};
}

template <class R> Complex<R> negate(Complex<R> value) {
  return {-value.real, -value.imag};
}

template <class R> Complex<R> multiply(Complex<R> a, Complex<R> b) {
  return {a.real * b.real - a.imag * b.imag,
          a.real * b.imag + a.imag * b.real};
}

template <class R> Complex<R> multiply(Complex<R> a, const R &b) {
  return {a.real * b, a.imag * b};
}

template <class R> Complex<R> conjugate(Complex<R> value) {
  return {value.real, -value.imag};
}

template <class R> Complex<R> unit_power(Complex<R> base, int exponent) {
  if (exponent < 0) {
    base = conjugate(base);
    exponent = -exponent;
  }
  Complex<R> result{R(1), R(0)};
  while (exponent > 0) {
    if (exponent & 1)
      result = multiply(result, base);
    base = multiply(base, base);
    exponent >>= 1;
  }
  return result;
}

template <class R> struct Scaled {
  R mantissa;
  long long exponent;

  Scaled() : mantissa(0), exponent(0) {}
  explicit Scaled(const R &value) : mantissa(value), exponent(0) {
    normalize();
  }
  Scaled(const R &value, long long exponent_value)
      : mantissa(value), exponent(exponent_value) {
    normalize();
  }
  bool zero() const { return mantissa == R(0); }
  void normalize() {
    if (mantissa == R(0)) {
      exponent = 0;
      return;
    }
    const long long shift = Ops<R>::exponent2(mantissa);
    mantissa = Ops<R>::scale2(mantissa, -shift);
    exponent += shift;
  }
};

template <class R> Scaled<R> add(Scaled<R> a, Scaled<R> b) {
  if (a.zero())
    return b;
  if (b.zero())
    return a;
  if (a.exponent < b.exponent)
    std::swap(a, b);
  const long long difference = a.exponent - b.exponent;
  if (difference > Ops<R>::bits() + 4)
    return a;
  return Scaled<R>(a.mantissa + Ops<R>::scale2(b.mantissa, -difference),
                   a.exponent);
}

template <class R> Scaled<R> negate(Scaled<R> value) {
  value.mantissa = -value.mantissa;
  return value;
}

template <class R> Scaled<R> subtract(Scaled<R> a, Scaled<R> b) {
  return add(a, negate(b));
}

template <class R> Scaled<R> multiply(const Scaled<R> &a, const Scaled<R> &b) {
  if (a.zero() || b.zero())
    return Scaled<R>();
  return Scaled<R>(a.mantissa * b.mantissa, a.exponent + b.exponent);
}

template <class R> Scaled<R> multiply(const Scaled<R> &a, const R &b) {
  if (a.zero() || b == R(0))
    return Scaled<R>();
  return Scaled<R>(a.mantissa * b, a.exponent);
}

template <class R> Scaled<R> divide(const Scaled<R> &a, const R &b) {
  return Scaled<R>(a.mantissa / b, a.exponent);
}

template<class R> Scaled<R> divide(const Scaled<R> &a, const Scaled<R> &b) {
  return Scaled<R>(a.mantissa/b.mantissa,a.exponent-b.exponent);
}
template<class R> Scaled<R> root(const Scaled<R> &a) {
  const long long half = a.exponent/2, remainder = a.exponent-2*half;
  return Scaled<R>(sqrt(Ops<R>::scale2(a.mantissa,remainder)),half);
}
template<class R> R unscale(const Scaled<R> &a) {
  return Ops<R>::scale2(a.mantissa,a.exponent);
}

template <class R> struct ScaledComplex {
  Scaled<R> real;
  Scaled<R> imag;
};

template <class R> ScaledComplex<R> scaled(Complex<R> value) {
  return {Scaled<R>(value.real), Scaled<R>(value.imag)};
}

template <class R>
ScaledComplex<R> add(ScaledComplex<R> a, ScaledComplex<R> b) {
  return {add(a.real, b.real), add(a.imag, b.imag)};
}

template <class R> ScaledComplex<R> negate(ScaledComplex<R> value) {
  return {negate(value.real), negate(value.imag)};
}

template <class R>
ScaledComplex<R> multiply(const ScaledComplex<R> &a, const Scaled<R> &b) {
  return {multiply(a.real, b), multiply(a.imag, b)};
}

template <class R>
ScaledComplex<R> multiply(const ScaledComplex<R> &a, const R &b) {
  return {multiply(a.real, b), multiply(a.imag, b)};
}

template <class R>
ScaledComplex<R> multiply(const ScaledComplex<R> &a, Complex<R> b) {
  return {subtract(multiply(a.real, b.real), multiply(a.imag, b.imag)),
          add(multiply(a.real, b.imag), multiply(a.imag, b.real))};
}

template <class R>
ScaledComplex<R> multiply(const ScaledComplex<R> &a,
                          const ScaledComplex<R> &b) {
  return {subtract(multiply(a.real, b.real), multiply(a.imag, b.imag)),
          add(multiply(a.real, b.imag), multiply(a.imag, b.real))};
}

template <class R> double output(const Scaled<R> &value) {
  if (value.zero())
    return 0.0;
  if (value.exponent > std::numeric_limits<int>::max())
    return std::copysign(std::numeric_limits<double>::infinity(),
                         Ops<R>::value(value.mantissa));
  if (value.exponent < std::numeric_limits<int>::min())
    return std::copysign(0.0, Ops<R>::value(value.mantissa));
  return std::ldexp(Ops<R>::value(value.mantissa),
                    static_cast<int>(value.exponent));
}

template <class R>
void store_precision_value(const Scaled<R> &value, std::size_t output_index,
                           std::size_t value_count, double *limbs,
                           std::int64_t *exponents) {
  if (limbs == nullptr || exponents == nullptr)
    return;
  LimbAccess<R>::store(value.mantissa, value.exponent, output_index,
                       value_count, limbs, exponents);
}
} // namespace drd_local_spherical_scaled
