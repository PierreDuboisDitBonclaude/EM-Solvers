#pragma once
#include "swe_ring_nyquist.hpp"
#ifdef _OPENMP
#include <omp.h>
#endif
#include <qd/dd_real.h>
#include <qd/qd_real.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace drd_swe_project_qd {
static int last_openmp_threads_used=1;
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
                    std::size_t output_index, std::size_t value_count,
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
      const std::size_t index =
          output_index + value_count * static_cast<std::size_t>(limb);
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
      const std::size_t index =
          output_index + value_count * static_cast<std::size_t>(limb);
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

template <class R> Complex<R> multiply(Complex<R> a, Complex<R> b) {
  return {a.real * b.real - a.imag * b.imag,
          a.real * b.imag + a.imag * b.real};
}

template <class R> Complex<R> multiply(Complex<R> a, const R &b) {
  return {a.real * b, a.imag * b};
}

template <class R> Complex<R> conjugate(Complex<R> a) {
  return {a.real, -a.imag};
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

template <class R>
void regular_radial(int order_count, const R &argument,
                    std::vector<Scaled<R>> &radial,
                    std::vector<Scaled<R>> &radial_two) {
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
    const int extra = std::max(96, Ops<R>::bits() + 16);
    const int limit = highest + extra;
    std::vector<Scaled<R>> work(static_cast<std::size_t>(limit + 2));
    work[static_cast<std::size_t>(limit)] = Scaled<R>(R(1));
    for (int n = limit; n >= 1; --n)
      work[static_cast<std::size_t>(n - 1)] = subtract(
          multiply(work[static_cast<std::size_t>(n)], R(2 * n + 1) / argument),
          work[static_cast<std::size_t>(n + 1)]);
    const Scaled<R> normalization = Scaled<R>(
        j[0].mantissa / work[0].mantissa, j[0].exponent - work[0].exponent);
    for (int n = 0; n <= highest; ++n)
      j[static_cast<std::size_t>(n)] =
          multiply(work[static_cast<std::size_t>(n)], normalization);
  }
  radial.resize(static_cast<std::size_t>(order_count));
  radial_two.resize(static_cast<std::size_t>(order_count));
  for (int n = 1; n <= order_count; ++n) {
    radial[static_cast<std::size_t>(n - 1)] = j[static_cast<std::size_t>(n)];
    radial_two[static_cast<std::size_t>(n - 1)] = divide(
        subtract(multiply(j[static_cast<std::size_t>(n - 1)], R(n + 1)),
                 multiply(j[static_cast<std::size_t>(n + 1)], R(n))),
        R(2 * n + 1));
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

// Bound once by the MEX gateway; immutable throughout its OpenMP regions.
struct CurrentTransport {
  const double *data = nullptr;
  std::size_t sources = 0, targets = 0, values = 0;
  int components = 0;
  double conjugation = 1;
  explicit CurrentTransport(const double *wire = nullptr) {
    if (!wire) return;
    sources = static_cast<std::size_t>(wire[0]);
    targets = static_cast<std::size_t>(wire[1]);
    components = static_cast<int>(wire[2]);
    values = static_cast<std::size_t>(wire[3]);
    conjugation = wire[4]; data = wire + 5;
  }
  std::size_t center() const { return 7*sources; }
  std::size_t rotation() const { return center()+3; }
  std::size_t target() const { return center()+12; }
  std::size_t physics() const { return target()+3*targets; }
};
static CurrentTransport precise_input;

template<class R> Scaled<R> input_scaled(std::size_t slot, bool imaginary,
                                         double fallback = 0) {
  if (!precise_input.data) return Scaled<R>(R(fallback));
  Scaled<R> value;
  const auto &t = precise_input;
  const int side = imaginary ? t.components : 0;
  for (int c = 0; c < t.components; ++c) {
    const double mantissa = t.data[slot+t.values*(side+c)];
    const long long exponent = static_cast<long long>(
        t.data[slot+t.values*(side+2*t.components+c)]);
    value = add(value, Scaled<R>(R(mantissa),exponent));
  }
  return value;
}
template<class R> R input_real(std::size_t slot, double fallback = 0) {
  const auto v = input_scaled<R>(slot,false,fallback);
  return Ops<R>::scale2(v.mantissa,v.exponent);
}
template<class R> ScaledComplex<R> input_current(std::size_t point,
                                                int component,
                                                const double *re,
                                                const double *im,
                                                std::size_t count,
                                                bool local) {
  const std::size_t index = point+count*component;
  if (!precise_input.data)
    return scaled(Complex<R>{R(re[index]),R(im ? (local ? -im[index] : im[index]) : 0)});
  ScaledComplex<R> sum{};
  for (int c = 0; c < 3; ++c) {
    const std::size_t slot = 3*count+point+count*c;
    ScaledComplex<R> j{input_scaled<R>(slot,false),input_scaled<R>(slot,true)};
    j.imag = multiply(j.imag,R(precise_input.conjugation));
    const R rotation = local ? R(c==component ? 1 : 0) :
        input_real<R>(precise_input.rotation()+c+3*component);
    sum = add(sum,multiply(j,rotation));
  }
  return sum;
}
template<class R> Scaled<R> input_coordinate(std::size_t point, int component,
                                     const double *xyz, const double *center,
                                     std::size_t count, bool target, bool local) {
  if (!precise_input.data) return subtract(Scaled<R>(R(xyz[point+count*component])),Scaled<R>(R(center[component])));
  Scaled<R> sum;
  for (int c=0;c<3;++c) {
    const std::size_t start = target ? precise_input.target() : 0;
    const auto relative = subtract(input_scaled<R>(start+point+count*c,false),
        input_scaled<R>(precise_input.center()+c,false));
    const R rotation = local ? R(c==component ? 1 : 0) :
        input_real<R>(precise_input.rotation()+c+3*component);
    sum = add(sum,multiply(relative,rotation));
  }
  return sum;
}
struct FieldPrecisionOutput {
  double *real_limbs = nullptr, *imag_limbs = nullptr;
  std::int64_t *real_exponents = nullptr, *imag_exponents = nullptr;
};
static FieldPrecisionOutput electric_output, magnetic_output;

struct Rings {
  std::vector<int> ids;
  std::vector<std::vector<std::size_t>> rows;
};

inline Rings group_rings(const double *ring_id, std::size_t point_count) {
  Rings result;
  for (std::size_t point = 0; point < point_count; ++point) {
    const int id = static_cast<int>(ring_id[point]);
    auto found = std::find(result.ids.begin(), result.ids.end(), id);
    if (found == result.ids.end()) {
      result.ids.push_back(id);
      result.rows.emplace_back();
      found = result.ids.end() - 1;
    }
    result.rows[static_cast<std::size_t>(found - result.ids.begin())]
        .push_back(point);
  }
  return result;
}

template <class R>
void spectrum_for_ring(const std::vector<std::size_t> &rows, int m,
                       const double *xyz, const double *current_real,
                       const double *current_imag, const double *weights,
                       const double *center, std::size_t point_count,
                       ScaledComplex<R> &jr_sum, ScaledComplex<R> &jt_sum,
                       ScaledComplex<R> &jp_sum, Scaled<R> &radius, R &sine, R &cosine) {
  jr_sum = {};
  jt_sum = {};
  jp_sum = {};
  bool first = true;
  for (const std::size_t point : rows) {
    const auto x = input_coordinate<R>(point,0,xyz,center,point_count,false,false);
    const auto y = input_coordinate<R>(point,1,xyz,center,point_count,false,false);
    const auto z = input_coordinate<R>(point,2,xyz,center,point_count,false,false);
    const auto rho = root(add(multiply(x,x),multiply(y,y)));
    const auto r = root(add(multiply(rho,rho),multiply(z,z)));
    const R st = unscale(divide(rho,r)), ct = unscale(divide(z,r));
    const R cp = rho.zero() ? R(1) : unscale(divide(x,rho));
    const R sp = rho.zero() ? R(0) : unscale(divide(y,rho));
    if (first) {
      radius = r;
      sine = st;
      cosine = ct;
      first = false;
    }
    const ScaledComplex<R> jx = input_current<R>(point,0,current_real,current_imag,point_count,false), jy = input_current<R>(point,1,current_real,current_imag,point_count,false), jz = input_current<R>(point,2,current_real,current_imag,point_count,false);
    ScaledComplex<R> jr = add(add(multiply(jx, st * cp), multiply(jy, st * sp)),
                        multiply(jz, ct));
    ScaledComplex<R> jt = add(add(multiply(jx, ct * cp), multiply(jy, ct * sp)),
                        multiply(jz, -st));
    ScaledComplex<R> jp = add(multiply(jx, -sp), multiply(jy, cp));
    const Complex<R> phase = unit_power(Complex<R>{cp, -sp}, m);
    const Scaled<R> weight = input_scaled<R>(6*point_count+point,false,weights[point]);
    jr_sum = add(jr_sum, multiply(multiply(jr, phase), weight));
    jt_sum = add(jt_sum, multiply(multiply(jt, phase), weight));
    jp_sum = add(jp_sum, multiply(multiply(jp, phase), weight));
  }
}

template<class R>
void spectrum_energies(const double *xyz, const double *current_real,
    const double *current_imag, const double *weights, const double *ring_id,
    const double *center, std::size_t point_count, const double *m_values,
    int mode_count, double *energies, bool parallel) {
  const Rings rings=group_rings(ring_id,point_count);
  std::vector<Scaled<R>> precise_energy(static_cast<std::size_t>(mode_count));
#pragma omp parallel if(parallel)
  {
#pragma omp for schedule(dynamic,1)
    for(int mi=0;mi<mode_count;++mi) {
      Scaled<R> energy;
      const int m = static_cast<int>(m_values[mi]);
      for(const auto &rows:rings.rows) {
        if (!swe_ring_resolves_mode(m, rows.size())) continue;
        ScaledComplex<R> jr,jt,jp; Scaled<R> radius;
        R sine(0),cosine(1);
        spectrum_for_ring(rows,m,xyz,current_real,
            current_imag,weights,center,point_count,jr,jt,jp,radius,sine,cosine);
        for(const auto &v:{jr,jt,jp})
          energy=add(energy,add(multiply(v.real,v.real),multiply(v.imag,v.imag)));
      }
      precise_energy[mi]=energy;
    }
    Ops<R>::worker_cleanup();
  }
  long long largest=std::numeric_limits<long long>::min();
  for(const auto &v:precise_energy) if(!v.zero()) largest=std::max(largest,v.exponent);
  for(int mi=0;mi<mode_count;++mi) {
    const auto &v=precise_energy[mi];
    energies[mi]=v.zero()?0:output(Scaled<R>(v.mantissa,v.exponent-largest));
  }
}

template <class R>
void evaluate_mode(int order_count, int mode_index, int m,
                   const Rings &rings, const double *xyz,
                   const double *current_real, const double *current_imag,
                   const double *weights, const double *center,
                   std::size_t point_count, const Scaled<R> &wave_number,
                   const Scaled<R> &impedance, double *q1_real, double *q1_imag,
                   double *q2_real, double *q2_imag, int mode_count,
                   double *q1_real_limbs, std::int64_t *q1_real_exponents,
                   double *q1_imag_limbs, std::int64_t *q1_imag_exponents,
                   double *q2_real_limbs, std::int64_t *q2_real_exponents,
                   double *q2_imag_limbs, std::int64_t *q2_imag_exponents) {
  std::vector<ScaledComplex<R>> q1(static_cast<std::size_t>(order_count));
  std::vector<ScaledComplex<R>> q2(static_cast<std::size_t>(order_count));
  const int absolute_m = std::abs(m);
  for (const auto &rows : rings.rows) {
    if (!swe_ring_resolves_mode(m, rows.size())) continue;
    ScaledComplex<R> jr, jt, jp;
    Scaled<R> radius; R sine(0), cosine(1);
    spectrum_for_ring(rows, m, xyz, current_real, current_imag, weights,
                      center, point_count, jr, jt, jp, radius, sine, cosine);
    std::vector<Scaled<R>> radial, radial_two, p, d;
    const R argument = unscale(multiply(wave_number,radius));
    regular_radial(order_count, argument, radial, radial_two);
    angular(order_count, absolute_m, sine, cosine, p, d);
    for (int n = std::max(1, absolute_m); n <= order_count; ++n) {
      const Scaled<R> v = Ops<R>::value(sine) == 0.0
                              ? (absolute_m == 1
                                     ? multiply(d[static_cast<std::size_t>(n)],
                                                Ops<R>::value(cosine) >= 0.0
                                                    ? R(m)
                                                    : R(-m))
                                     : Scaled<R>())
                              : multiply(p[static_cast<std::size_t>(n)],
                                         R(m) / sine);
      const Scaled<R> beta = multiply(
          radial[static_cast<std::size_t>(n - 1)],
          (R(n) * R(n + 1)) / argument);
      const ScaledComplex<R> first_tangent = add(
          multiply(multiply(jt, v), Complex<R>{R(0), R(-1)}),
          negate(multiply(jp, d[static_cast<std::size_t>(n)])));
      q1[static_cast<std::size_t>(n - 1)] = add(
          q1[static_cast<std::size_t>(n - 1)],
          multiply(first_tangent, radial[static_cast<std::size_t>(n - 1)]));
      const ScaledComplex<R> radial_current =
          multiply(multiply(jr, p[static_cast<std::size_t>(n)]), beta);
      const ScaledComplex<R> second_tangent = add(
          multiply(jt, d[static_cast<std::size_t>(n)]),
          multiply(multiply(jp, v), Complex<R>{R(0), R(-1)}));
      q2[static_cast<std::size_t>(n - 1)] = add(
          q2[static_cast<std::size_t>(n - 1)],
          add(radial_current,
              multiply(second_tangent,
                       radial_two[static_cast<std::size_t>(n - 1)])));
    }
  }
  for (int n = std::max(1, absolute_m); n <= order_count; ++n) {
    R alpha = R(1) /
              sqrt(R(2) * Ops<R>::pi() * R(n) * R(n + 1));
    if (m > 0 && (m & 1))
      alpha = -alpha;
    const auto scale = multiply(multiply(wave_number,root(impedance)),-alpha);
    const auto first = multiply(q1[static_cast<std::size_t>(n - 1)], scale);
    const auto second = multiply(q2[static_cast<std::size_t>(n - 1)], scale);
    const std::size_t output_index =
        mode_index + static_cast<std::size_t>(mode_count) * (n - 1);
    q1_real[output_index] = output(first.real);
    q1_imag[output_index] = output(first.imag);
    q2_real[output_index] = output(second.real);
    q2_imag[output_index] = output(second.imag);
    const std::size_t value_count =
        static_cast<std::size_t>(mode_count) *
        static_cast<std::size_t>(order_count);
    store_precision_value(first.real, output_index, value_count, q1_real_limbs,
                          q1_real_exponents);
    store_precision_value(first.imag, output_index, value_count, q1_imag_limbs,
                          q1_imag_exponents);
    store_precision_value(second.real, output_index, value_count, q2_real_limbs,
                          q2_real_exponents);
    store_precision_value(second.imag, output_index, value_count, q2_imag_limbs,
                          q2_imag_exponents);
  }
}

template <class R>
void solve(int order_count, const double *xyz, const double *current_real,
           const double *current_imag, const double *weights,
           const double *ring_id, const double *center,
           std::size_t point_count, const double *m_values, int mode_count,
           double wave_number, double impedance, double *q1_real,
           double *q1_imag, double *q2_real, double *q2_imag,
           double *q1_real_limbs = nullptr,
           std::int64_t *q1_real_exponents = nullptr,
           double *q1_imag_limbs = nullptr,
           std::int64_t *q1_imag_exponents = nullptr,
           double *q2_real_limbs = nullptr,
           std::int64_t *q2_real_exponents = nullptr,
           double *q2_imag_limbs = nullptr,
           std::int64_t *q2_imag_exponents = nullptr,
           bool parallel = true) {
  int thread_capacity=1;
#ifdef _OPENMP
  thread_capacity=omp_get_max_threads();
#endif
  std::vector<unsigned char> used_threads(static_cast<std::size_t>(thread_capacity),0);
  const Rings rings = group_rings(ring_id, point_count);
#pragma omp parallel if (parallel)
  {
#pragma omp for schedule(dynamic, 1)
  for (int mode_index = 0; mode_index < mode_count; ++mode_index) {
#ifdef _OPENMP
    used_threads[omp_get_thread_num()]=1;
#else
    used_threads[0]=1;
#endif
    evaluate_mode<R>(order_count, mode_index,
                     static_cast<int>(m_values[mode_index]), rings, xyz,
                     current_real, current_imag, weights, center, point_count,
                     input_scaled<R>(precise_input.physics(),false,wave_number), input_scaled<R>(precise_input.physics()+1,false,impedance), q1_real, q1_imag, q2_real,
                     q2_imag, mode_count, q1_real_limbs, q1_real_exponents,
                     q1_imag_limbs, q1_imag_exponents, q2_real_limbs,
                     q2_real_exponents, q2_imag_limbs, q2_imag_exponents);
  }
    Ops<R>::worker_cleanup();
  }
  last_openmp_threads_used=0;
  for(auto used:used_threads) last_openmp_threads_used+=used;
}
} // namespace drd_swe_project_qd
