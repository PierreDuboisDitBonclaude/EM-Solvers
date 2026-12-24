#pragma once
#include "swe_openmp_runtime.hpp"
#include <qd/dd_real.h>
#include <qd/qd_real.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace drd_imported_swe_scaled {
template <class R> struct Ops;

template <> struct Ops<double> {
  static double pi() { return std::acos(-1.0); }
  static double value(double a) { return a; }
  static bool finite(double a) { return std::isfinite(a); }
  static bool coordinate_exponent(long long e) { return e>=-1074 && e<=1024; }
  static int bits() { return 53; }
  static long long exponent(double a) { int e=0; std::frexp(a,&e); return e; }
  static double scale2(double a, long long exponent) {
    return std::ldexp(a, static_cast<int>(exponent));
  }
};

template <> struct Ops<dd_real> {
  static dd_real pi() { return dd_real::_pi; }
  static double value(const dd_real &a) { return to_double(a); }
  static bool finite(const dd_real &a) { return std::isfinite(to_double(a)); }
  static bool coordinate_exponent(long long e) { return Ops<double>::coordinate_exponent(e); }
  static int bits() { return 106; }
  static long long exponent(const dd_real &a) { return Ops<double>::exponent(to_double(a)); }
  static dd_real scale2(const dd_real &a, long long exponent) {
    dd_real value=a;
    while(exponent>512) { value=value*std::ldexp(1.0,512);exponent-=512; }
    while(exponent< -512) { value=value*std::ldexp(1.0,-512);exponent+=512; }
    return value*std::ldexp(1.0,static_cast<int>(exponent));
  }
};

template <> struct Ops<qd_real> {
  static qd_real pi() { return qd_real::_pi; }
  static double value(const qd_real &a) { return to_double(a); }
  static bool finite(const qd_real &a) { return std::isfinite(to_double(a)); }
  static bool coordinate_exponent(long long e) { return Ops<double>::coordinate_exponent(e); }
  static int bits() { return 212; }
  static long long exponent(const qd_real &a) { return Ops<double>::exponent(to_double(a)); }
  static qd_real scale2(const qd_real &a, long long exponent) {
    qd_real value=a;
    while(exponent>512) { value=value*std::ldexp(1.0,512);exponent-=512; }
    while(exponent< -512) { value=value*std::ldexp(1.0,-512);exponent+=512; }
    return value*std::ldexp(1.0,static_cast<int>(exponent));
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
    if (zero()) { exponent=0; return; }
    const long long shift=Ops<R>::exponent(mantissa);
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

template <class R> Scaled<R> divide(const Scaled<R> &a, const Scaled<R> &b) {
  if (a.zero())
    return Scaled<R>();
  return Scaled<R>(a.mantissa / b.mantissa, a.exponent - b.exponent);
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

template <class R>
ScaledComplex<R> conjugate(ScaledComplex<R> value) {
  value.imag = negate(value.imag);
  return value;
}

template <class R>
ScaledComplex<R> divide(const ScaledComplex<R> &a,
                        const ScaledComplex<R> &b) {
  const Scaled<R> denominator =
      add(multiply(b.real, b.real), multiply(b.imag, b.imag));
  const auto numerator = multiply(a, conjugate(b));
  return {divide(numerator.real, denominator),
          divide(numerator.imag, denominator)};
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

template <class R>
void regular_radial(int order_count, const R &argument,
                    std::vector<Scaled<R>> &values) {
  const int highest = order_count + 1;
  std::vector<Scaled<R>> j(static_cast<std::size_t>(highest + 1));
  const R sine = sin(argument), cosine = cos(argument);
  j[0] = Scaled<R>(sine / argument);
  j[1] = Scaled<R>(sine / (argument * argument) - cosine / argument);
  if (Ops<R>::value(argument) > static_cast<double>(order_count) + 20.0) {
    for (int n = 1; n < highest; ++n)
      j[static_cast<std::size_t>(n + 1)] = subtract(
          multiply(j[static_cast<std::size_t>(n)], R(2 * n + 1) / argument),
          j[static_cast<std::size_t>(n - 1)]);
  } else {
    const int limit = highest + std::max(96, Ops<R>::bits() + 16);
    std::vector<Scaled<R>> work(static_cast<std::size_t>(limit + 2));
    work[static_cast<std::size_t>(limit)] = Scaled<R>(R(1));
    for (int n = limit; n >= 1; --n)
      work[static_cast<std::size_t>(n - 1)] = subtract(
          multiply(work[static_cast<std::size_t>(n)], R(2 * n + 1) / argument),
          work[static_cast<std::size_t>(n + 1)]);
    const Scaled<R> normalization(
        j[0].mantissa / work[0].mantissa, j[0].exponent - work[0].exponent);
    for (int n = 0; n <= highest; ++n)
      j[static_cast<std::size_t>(n)] =
          multiply(work[static_cast<std::size_t>(n)], normalization);
  }
  values = std::move(j);
}

template <class R>
void outgoing_radial(int order_count, const R &argument,
                     std::vector<ScaledComplex<R>> &radial,
                     std::vector<ScaledComplex<R>> &radial_two) {
  std::vector<Scaled<R>> j;
  regular_radial(order_count, argument, j);
  const int highest = order_count + 1;
  std::vector<Scaled<R>> y(static_cast<std::size_t>(highest + 1));
  const R sine = sin(argument), cosine = cos(argument);
  y[0] = Scaled<R>(-cosine / argument);
  y[1] = Scaled<R>(-cosine / (argument * argument) - sine / argument);
  for (int n = 1; n < highest; ++n)
    y[static_cast<std::size_t>(n + 1)] = subtract(
        multiply(y[static_cast<std::size_t>(n)], R(2 * n + 1) / argument),
        y[static_cast<std::size_t>(n - 1)]);
  radial.resize(static_cast<std::size_t>(order_count));
  radial_two.resize(static_cast<std::size_t>(order_count));
  for (int n = 1; n <= order_count; ++n) {
    radial[static_cast<std::size_t>(n - 1)] = {
        j[static_cast<std::size_t>(n)], y[static_cast<std::size_t>(n)]};
    radial_two[static_cast<std::size_t>(n - 1)] = {
        divide(subtract(multiply(j[static_cast<std::size_t>(n - 1)], R(n + 1)),
                        multiply(j[static_cast<std::size_t>(n + 1)], R(n))),
               Scaled<R>(R(2 * n + 1))),
        divide(subtract(multiply(y[static_cast<std::size_t>(n - 1)], R(n + 1)),
                        multiply(y[static_cast<std::size_t>(n + 1)], R(n))),
               Scaled<R>(R(2 * n + 1)))};
  }
}

template <class R>
void farfield_radial(int order_count,
                     std::vector<ScaledComplex<R>> &radial,
                     std::vector<ScaledComplex<R>> &radial_two) {
  radial.resize(static_cast<std::size_t>(order_count));
  radial_two.resize(static_cast<std::size_t>(order_count));
  const R scale = sqrt(R(4) * Ops<R>::pi());
  const Complex<R> minus_i{R(0), R(-1)};
  for (int n = 1; n <= order_count; ++n) {
    radial[static_cast<std::size_t>(n - 1)] =
        scaled(multiply(unit_power(minus_i, n + 1), scale));
    radial_two[static_cast<std::size_t>(n - 1)] =
        scaled(multiply(unit_power(minus_i, n), scale));
  }
}

template <class R>
void angular(int order_count, int absolute_m, const R &sine, const R &cosine,
             std::vector<Scaled<R>> &p, std::vector<Scaled<R>> &d) {
  p.assign(static_cast<std::size_t>(order_count + 1), Scaled<R>());
  d.assign(static_cast<std::size_t>(order_count + 1), Scaled<R>());
  Scaled<R> previous_p(R(1) / sqrt(R(2))), previous_d;
  for (int order = 1; order <= absolute_m; ++order) {
    const R factor = sqrt(R(2 * order + 1) / R(2 * order));
    const Scaled<R> next_p = multiply(previous_p, factor * sine);
    const Scaled<R> next_d = multiply(
        add(multiply(previous_p, cosine), multiply(previous_d, sine)), factor);
    previous_p = next_p;
    previous_d = next_d;
  }
  if (absolute_m >= 1) {
    p[static_cast<std::size_t>(absolute_m)] = previous_p;
    d[static_cast<std::size_t>(absolute_m)] = previous_d;
  }
  if (absolute_m >= order_count)
    return;
  const R factor = sqrt(R(2 * absolute_m + 3));
  Scaled<R> current_p = multiply(previous_p, factor * cosine);
  Scaled<R> current_d = multiply(
      add(multiply(previous_p, -sine), multiply(previous_d, cosine)), factor);
  p[static_cast<std::size_t>(absolute_m + 1)] = current_p;
  d[static_cast<std::size_t>(absolute_m + 1)] = current_d;
  for (int n = absolute_m + 2; n <= order_count; ++n) {
    const R nn(n), mm(absolute_m);
    const R a = sqrt((R(4) * nn * nn - R(1)) / (nn * nn - mm * mm));
    const R b = sqrt((R(2) * nn + R(1)) *
                     ((nn - R(1)) * (nn - R(1)) - mm * mm) /
                     ((R(2) * nn - R(3)) * (nn * nn - mm * mm)));
    const Scaled<R> next_p =
        subtract(multiply(current_p, a * cosine), multiply(previous_p, b));
    const Scaled<R> next_d = subtract(
        multiply(add(multiply(current_p, -sine),
                     multiply(current_d, cosine)),
                 a),
        multiply(previous_d, b));
    previous_p = current_p;
    previous_d = current_d;
    current_p = next_p;
    current_d = next_d;
    p[static_cast<std::size_t>(n)] = current_p;
    d[static_cast<std::size_t>(n)] = current_d;
  }
}

template <class R> struct PreparedInput {
  std::vector<R> sine, cosine, weight;
  std::vector<Complex<R>> azimuth;
  std::vector<ScaledComplex<R>> field[3];
};

template <class R>
void legendre_core(const R &z, int N, R &pn, R &derivative) {
  R previous(1); pn = z;
  for (int n = 2; n <= N; ++n) {
    const R next = (R(2*n-1)*z*pn-R(n-1)*previous)/R(n);
    previous = pn; pn = next;
  }
  derivative = R(N)*(z*pn-previous)/(z*z-R(1));
}

template <class R>
ScaledComplex<R> input_value(const double *real, const double *imag,
    std::size_t index, std::size_t count, int components) {
  if (components == 0)
    return scaled(Complex<R>{R(real[index]),R(imag ? imag[index] : 0.0)});
  ScaledComplex<R> value;
  for (int limb = 0; limb < components; ++limb) {
    const auto re = static_cast<long long>(real[index+count*(components+limb)]);
    const auto ie = imag ? static_cast<long long>(imag[index+count*(components+limb)]) : 0;
    value.real = add(value.real,Scaled<R>(R(real[index+count*limb]),re));
    value.imag = add(value.imag,Scaled<R>(R(imag ? imag[index+count*limb] : 0.0),ie));
  }
  return value;
}

// Private scalar/node buffer uses the same per-limb exponent contract as fields.
template <class R>
Scaled<R> boundary_value(const double *data, int row, int rows, int components) {
  Scaled<R> value;
  for (int l=0;l<components;++l)
    value = add(value,Scaled<R>(R(data[row+rows*l]),
        static_cast<long long>(data[row+rows*(components+l)])));
  return value;
}

template <class R> R unscaled(const Scaled<R> &value) {
  if (!Ops<R>::coordinate_exponent(value.exponent) && !value.zero())
    throw std::runtime_error("Dimensionless physical exponent exceeds the selected arithmetic range.");
  const R result = Ops<R>::scale2(value.mantissa,value.exponent);
  if ((result == R(0) && !value.zero()) || !Ops<R>::finite(result))
    throw std::runtime_error("Dimensionless physical input exceeds the selected arithmetic range.");
  return result;
}

template <class R> Scaled<R> scaled_sqrt(const Scaled<R> &value) {
  const long long half = value.exponent/2;
  return Scaled<R>(sqrt(Ops<R>::scale2(value.mantissa,value.exponent-2*half)),half);
}

template <class R> struct PhysicalInput {
  Scaled<R> k, eta, radius, reference;
};

template <class R>
PhysicalInput<R> physical_core(const double *data,int rows,int components) {
  auto get = [&](int row) { return boundary_value<R>(data,row,rows,components); };
  PhysicalInput<R> p;
  for (int row=0;row<9;++row)
    if (!(Ops<R>::value(get(row).mantissa)>0))
      throw std::runtime_error("Physical values must be positive at selected precision.");
  const auto two_pi = Scaled<R>(R(2)*Ops<R>::pi());
  const int k_mode = static_cast<int>(data[13]);
  const int eta_mode = static_cast<int>(data[14]);
  if (k_mode == 1) p.k = multiply(get(4),divide(get(0),get(15)));
  else if (k_mode == 2) p.k = multiply(divide(two_pi,get(7)),divide(get(0),get(15)));
  else p.k = multiply(two_pi,divide(get(0),get(1)));
  if (eta_mode == 1) p.eta = get(5);
  else if (eta_mode == 2) p.eta = divide(Scaled<R>(R(1)),get(6));
  else p.eta = scaled_sqrt(divide(get(2),get(3)));
  p.radius = get(8); p.reference = get(9);
  if (!(Ops<R>::value(p.k.mantissa)>0) || !(Ops<R>::value(p.eta.mantissa)>0) ||
      !(Ops<R>::value(p.radius.mantissa)>0))
    throw std::runtime_error("Physical values must be positive at selected precision.");
  return p;
}

template <class R>
PreparedInput<R> sampling_core(const double *theta, const double *weights,
    int ts, const double *phi, int ps, const double *const real[3],
    const double *const imag[3], int components, const double *boundary) {
  PreparedInput<R> out;
  out.sine.resize(ts); out.cosine.resize(ts); out.weight.resize(ts);
  out.azimuth.resize(ps);
  const std::size_t count = static_cast<std::size_t>(ts)*ps;
  double empty[6] = {};
  const double *meta = components && imag[0] ? imag[0]+count*(2*components) : empty;
  const R pi = Ops<R>::pi();
  const int rows = 16+ts+ps;
  auto node = [&](int row) { return unscaled(boundary_value<R>(boundary,row,rows,components)); };
  for (int t = 0; t < ts; ++t) {
    R angle = boundary ? node(16+t) : R(theta[t]);
    if (meta[0] == 3) {
      const double *physical = real[0]+count*(2*components);
      angle = boundary ? node(10)+angle*node(11) : R(physical[6])+angle*R(physical[7]);
    }
    if (meta[0] == 1 || meta[0] == 3) angle = angle*pi/R(180);
    R st = sin(angle), ct = cos(angle);
    if (meta[0] == 2) {
      for (int iteration = 0; iteration < 20; ++iteration) {
        R pn, derivative; legendre_core(ct,ts,pn,derivative);
        const R next = ct-pn/derivative;
        if (next == ct) break;
        ct = next;
      }
      st = sqrt(R(1)-ct*ct);
    } else if (angle == R(0)) {
      st = R(0); ct = R(1);
    } else if (angle == pi) {
      st = R(0); ct = R(-1);
    }
    out.sine[t] = st; out.cosine[t] = ct;
    R weight(weights[t]);
    if (meta[2] == 1) {
      R pn, derivative; legendre_core(ct,ts,pn,derivative);
      weight = R(2)/((R(1)-ct*ct)*derivative*derivative);
    } else if (meta[2] == 2) {
      const int K = ts-1;
      if (t == 0 || t == K)
        weight = R(1)/R(K*K-(K%2 == 0 ? 1 : 0));
      else {
        const R a = pi*R(t)/R(K);
        R v(1);
        for (int j = 1; j <= (K-1)/2; ++j)
          v = v-R(2)*cos(R(2*j)*a)/R(4*j*j-1);
        if (K%2 == 0) v = v-cos(R(K)*a)/R(K*K-1);
        weight = R(2)*v/R(K);
      }
    }
    out.weight[t] = weight;
  }
  for (int p = 0; p < ps; ++p) {
    R angle = boundary ? node(16+ts+p) : R(phi[p]);
    if (meta[1] == 1) angle = angle*pi/R(180);
    else if (meta[1] == 2) angle = R(2*p)*pi/R(ps);
    out.azimuth[p] = {cos(angle),sin(angle)};
  }
  for (int c = 0; c < 3; ++c) {
    out.field[c].resize(count);
    for (std::size_t i = 0; i < count; ++i)
      out.field[c][i] = input_value<R>(real[c],imag[c],i,count,components);
  }
  if (meta[5] != 0) {
    const double *codes = real[0]+count*(2*components+1);
    const double *angles = imag[0]+count*(2*components+1);
    for (std::size_t i = 0; i < count; ++i) {
      const int code = static_cast<int>(codes[i]);
      if (std::abs(code) == 1) continue;
      auto ex = out.field[1][i], ey = out.field[2][i];
      if (std::abs(code) == 2) {
        const R inv = R(1)/sqrt(R(2));
        ex = multiply(add(out.field[1][i],out.field[2][i]),inv);
        ey = multiply(multiply(add(out.field[1][i],negate(out.field[2][i])),inv),
            Complex<R>{R(0),R(code > 0 ? -1 : 1)});
      }
      const R a = R(angles[i])*pi/R(180), sn = sin(a), cs = cos(a);
      out.field[1][i] = add(multiply(ex,cs),multiply(ey,sn));
      out.field[2][i] = add(multiply(ex,-sn),multiply(ey,cs));
    }
  }
  if (meta[3] == 0) return out;
  const R phi0 = (boundary ? node(12) : R(meta[4]))*pi/R(180), c0 = cos(phi0), s0 = sin(phi0);
  for (int t = 0; t < ts; ++t) {
    const auto et0 = out.field[1][ps*t], ep0 = out.field[2][ps*t];
    for (int p = 0; p < ps; ++p) {
      const R cp = out.azimuth[p].real, sp = out.azimuth[p].imag;
      const R cd = cp*c0+sp*s0, sd = sp*c0-cp*s0;
      auto et = et0, ep = ep0;
      if (meta[3] == 1) {
        et = add(multiply(et0,cd),multiply(ep0,sd));
        ep = add(multiply(et0,-sd),multiply(ep0,cd));
      } else if (meta[3] == 2 || meta[3] == 3) {
        const Complex<R> phase{cd,meta[3] == 2 ? -sd : sd};
        et = multiply(et0,phase); ep = multiply(ep0,phase);
      }
      out.field[1][p+ps*t] = et; out.field[2][p+ps*t] = ep;
    }
    if (out.sine[t] == R(0)) {
      ScaledComplex<R> vx, vy;
      const R ct = out.cosine[t];
      for (int p = 0; p < ps; ++p) {
        const R cp = out.azimuth[p].real, sp = out.azimuth[p].imag;
        const auto et = out.field[1][p+ps*t], ep = out.field[2][p+ps*t];
        vx = add(vx,add(multiply(et,ct*cp),multiply(ep,-sp)));
        vy = add(vy,add(multiply(et,ct*sp),multiply(ep,cp)));
      }
      vx = multiply(vx,R(1)/R(ps)); vy = multiply(vy,R(1)/R(ps));
      for (int p = 0; p < ps; ++p) {
        const R cp = out.azimuth[p].real, sp = out.azimuth[p].imag;
        out.field[1][p+ps*t] = add(multiply(vx,ct*cp),multiply(vy,ct*sp));
        out.field[2][p+ps*t] = add(multiply(vx,-sp),multiply(vy,cp));
      }
    }
  }
  return out;
}

template <class R>
void spectrum(int m, int component, int ps, int ts,
    const PreparedInput<R> &input, std::vector<ScaledComplex<R>> &result) {
  result.assign(ts,ScaledComplex<R>());
  const R dphi = R(2)*Ops<R>::pi()/R(ps);
  for (int t = 0; t < ts; ++t) {
    ScaledComplex<R> sum;
    for (int p = 0; p < ps; ++p)
      sum = add(sum,multiply(input.field[component][p+ps*t],unit_power(input.azimuth[p],m)));
    result[t] = multiply(sum,dphi*input.weight[t]);
  }
}

template <class R>
void evaluate_mode(int order_count, int output_m, const double *theta,
                   const double *theta_weights, int theta_count,
                   const double *phi, int phi_count, const double *er_real,
                   const double *er_imag, const double *et_real,
                   const double *et_imag, const double *ep_real,
                   const double *ep_imag, bool farfield,
                   const PhysicalInput<R> &physical, double *q_real, double *q_imag,
                   double *q_real_limbs, std::int64_t *q_real_exponents,
                   double *q_imag_limbs, std::int64_t *q_imag_exponents,
                   int input_components, const PreparedInput<R> &input) {
  const int analysis_m = -output_m;
  const int absolute_m = std::abs(analysis_m);
  std::vector<ScaledComplex<R>> cr, ct, cp;
  spectrum(analysis_m,0,phi_count,theta_count,input,cr);
  spectrum(analysis_m,1,phi_count,theta_count,input,ct);
  spectrum(analysis_m,2,phi_count,theta_count,input,cp);

  std::vector<ScaledComplex<R>> radial, radial_two;
  const R argument = farfield ? R(1) : unscaled(multiply(physical.k,physical.radius));
  if (farfield)
    farfield_radial(order_count, radial, radial_two);
  else
    outgoing_radial(order_count, argument, radial, radial_two);

  std::vector<ScaledComplex<R>> s1(static_cast<std::size_t>(order_count));
  std::vector<ScaledComplex<R>> s2(static_cast<std::size_t>(order_count));
  for (int theta_index = 0; theta_index < theta_count; ++theta_index) {
    const R sine = input.sine[theta_index], cosine = input.cosine[theta_index];
    const bool north = sine == R(0) && Ops<R>::value(cosine) > 0;
    const bool south = sine == R(0) && Ops<R>::value(cosine) < 0;
    std::vector<Scaled<R>> p, d;
    angular(order_count, absolute_m, sine, cosine, p, d);
    for (int n = std::max(1, absolute_m); n <= order_count; ++n) {
      const Scaled<R> v = north || south
                              ? (absolute_m == 1
                                     ? multiply(d[static_cast<std::size_t>(n)],
                                                (north ? R(analysis_m)
                                                       : R(-analysis_m)))
                                     : Scaled<R>())
                              : multiply(p[static_cast<std::size_t>(n)],
                                         R(analysis_m) / sine);
      const auto radial_projection =
          multiply(cr[static_cast<std::size_t>(theta_index)],
                   p[static_cast<std::size_t>(n)]);
      const auto d_phi_projection =
          multiply(cp[static_cast<std::size_t>(theta_index)],
                   d[static_cast<std::size_t>(n)]);
      const auto m_theta_projection =
          multiply(ct[static_cast<std::size_t>(theta_index)], v);
      const auto d_theta_projection =
          multiply(ct[static_cast<std::size_t>(theta_index)],
                   d[static_cast<std::size_t>(n)]);
      const auto m_phi_projection =
          multiply(cp[static_cast<std::size_t>(theta_index)], v);
      const R alpha_sign = analysis_m > 0 && (analysis_m & 1) ? R(-1) : R(1);
      const R alpha = alpha_sign /
                      sqrt(R(2) * Ops<R>::pi() * R(n) * R(n + 1));
      const auto first_projection = add(
          multiply(m_theta_projection, Complex<R>{R(0), R(1)}),
          negate(d_phi_projection));
      s1[static_cast<std::size_t>(n - 1)] = add(
          s1[static_cast<std::size_t>(n - 1)],
          multiply(multiply(radial[static_cast<std::size_t>(n - 1)], alpha),
                   first_projection));
      const auto second_projection = add(
          d_theta_projection,
          multiply(m_phi_projection, Complex<R>{R(0), R(1)}));
      auto second = multiply(
          multiply(radial_two[static_cast<std::size_t>(n - 1)], alpha),
          second_projection);
      if (!farfield) {
        const R beta = R(n * (n + 1)) / argument;
        second = add(second,
                     multiply(multiply(
                                  radial[static_cast<std::size_t>(n - 1)],
                                  alpha * beta),
                              radial_projection));
      }
      s2[static_cast<std::size_t>(n - 1)] =
          add(s2[static_cast<std::size_t>(n - 1)], second);
    }
  }

  auto integration = divide(scaled_sqrt(physical.eta),physical.k);
  if (std::abs(output_m) & 1)
    integration = negate(integration);
  for (int n = std::max(1, std::abs(output_m)); n <= order_count; ++n) {
    const auto denominator_one =
        multiply(radial[static_cast<std::size_t>(n - 1)],
                 radial[static_cast<std::size_t>(n - 1)]);
    auto denominator_two =
        multiply(radial_two[static_cast<std::size_t>(n - 1)],
                 radial_two[static_cast<std::size_t>(n - 1)]);
    if (!farfield) {
      denominator_two = add(
          denominator_two,
          multiply(denominator_one,
                   R(n * (n + 1)) / (argument * argument)));
    }
    auto q1 = divide(multiply(s1[static_cast<std::size_t>(n - 1)],
                                    integration),
                           denominator_one);
    auto q2 = divide(multiply(s2[static_cast<std::size_t>(n - 1)],
                                    integration),
                           denominator_two);
    if (input_components > 0) {
      const double *metadata = er_real + static_cast<std::size_t>(phi_count) * theta_count * (2 * input_components);
      auto factor = scaled(Complex<R>{R(1),R(0)});
      if (metadata[0] != 0.0)
        factor = {Scaled<R>(),divide(Scaled<R>(R(1)),physical.eta)};
      if (!physical.reference.zero()) {
        const R kr = unscaled(multiply(physical.k,physical.reference));
        factor = multiply(factor, multiply(Complex<R>{cos(kr), -sin(kr)},
                          sqrt(R(4) * Ops<R>::pi()) * kr));
      }
      q1 = multiply(q1, factor);
      q2 = multiply(q2, factor);
    }
    const std::size_t base = static_cast<std::size_t>(
        2 * (output_m + order_count) +
        2 * (2 * order_count + 1) * (n - 1));
    q_real[base] = output(q1.real);
    q_imag[base] = output(q1.imag);
    q_real[base + 1] = output(q2.real);
    q_imag[base + 1] = output(q2.imag);
    const std::size_t value_count = static_cast<std::size_t>(
        2 * (2 * order_count + 1) * order_count);
    store_precision_value(q1.real, base, value_count, q_real_limbs,
                          q_real_exponents);
    store_precision_value(q1.imag, base, value_count, q_imag_limbs,
                          q_imag_exponents);
    store_precision_value(q2.real, base + 1, value_count, q_real_limbs,
                          q_real_exponents);
    store_precision_value(q2.imag, base + 1, value_count, q_imag_limbs,
                          q_imag_exponents);
  }
}

template <class R>
void solve(int order_count, const double *theta, const double *theta_weights,
           int theta_count, const double *phi, int phi_count,
           const double *er_real, const double *er_imag, const double *et_real,
           const double *et_imag, const double *ep_real, const double *ep_imag,
           bool farfield, double radius, double wave_number, double admittance,
           int maximum_m, double *q_real, double *q_imag,
           double *q_real_limbs = nullptr,
           std::int64_t *q_real_exponents = nullptr,
           double *q_imag_limbs = nullptr,
           std::int64_t *q_imag_exponents = nullptr,
           bool parallel = true, int input_components = 0,
           const double *boundary = nullptr, int *observed_threads = nullptr,
           double *physical_limbs = nullptr, std::int64_t *physical_exponents = nullptr) {
  drd_swe_runtime::retain_openmp();
  PhysicalInput<R> physical;
  if (boundary) physical = physical_core<R>(boundary,16+theta_count+phi_count,input_components);
  else physical = {Scaled<R>(R(wave_number)),Scaled<R>(R(admittance)),
      Scaled<R>(R(farfield?1.0:radius)),Scaled<R>()};
  if (boundary && physical_limbs && physical_exponents) {
    for (int row=0;row<8;++row) {
      auto value=boundary_value<R>(boundary,row,16+theta_count+phi_count,input_components);
      if (row==4) value=physical.k;
      else if (row==5) value=physical.eta;
      else if (row==6) value=divide(Scaled<R>(R(1)),physical.eta);
      else if (row==7) value=divide(Scaled<R>(R(2)*Ops<R>::pi()),physical.k);
      store_precision_value(value,row,8,physical_limbs,physical_exponents);
    }
  }
  if (!farfield) (void)unscaled(multiply(physical.k,physical.radius));
  if (!physical.reference.zero()) (void)unscaled(multiply(physical.k,physical.reference));
  const double *real[3] = {er_real,et_real,ep_real};
  const double *imag[3] = {er_imag,et_imag,ep_imag};
  const auto input = sampling_core<R>(theta,theta_weights,theta_count,phi,phi_count,real,imag,input_components,boundary);
  int threads = 1;
#pragma omp parallel for schedule(dynamic, 1) if (parallel)
  for (int output_m = -maximum_m; output_m <= maximum_m; ++output_m) {
#ifdef _OPENMP
    if (output_m == -maximum_m) threads = omp_get_num_threads();
#endif
    evaluate_mode<R>(order_count, output_m, theta, theta_weights, theta_count,
                     phi, phi_count, er_real, er_imag, et_real, et_imag,
                     ep_real, ep_imag, farfield, physical, q_real, q_imag, q_real_limbs,
                     q_real_exponents, q_imag_limbs, q_imag_exponents, input_components, input);
  }
  if (observed_threads) *observed_threads = threads;
}
} // namespace drd_imported_swe_scaled
