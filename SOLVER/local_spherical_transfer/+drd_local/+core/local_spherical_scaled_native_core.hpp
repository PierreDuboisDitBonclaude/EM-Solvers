#pragma once
#ifdef _OPENMP
#include <omp.h>
#endif
#include "local_spherical_scaled_native_arithmetic.hpp"

#include <cstddef>
#include <vector>

namespace drd_local_spherical_scaled {
static int last_openmp_threads_used=1;
static std::vector<unsigned char> last_projection_workers, last_target_workers;
template <class R>
void regular_values(int order_count, const R &argument,
                    std::vector<Scaled<R>> &j) {
  const int highest = order_count + 1;
  j.assign(static_cast<std::size_t>(highest + 1), Scaled<R>());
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
}

template <class R>
void regular_radial(int order_count, const R &argument,
                    std::vector<Scaled<R>> &radial,
                    std::vector<Scaled<R>> &radial_two) {
  std::vector<Scaled<R>> j;
  regular_values(order_count, argument, j);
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
void hankel_radial(int order_count, const R &argument, bool second_kind,
                   std::vector<ScaledComplex<R>> &radial,
                   std::vector<ScaledComplex<R>> &radial_two) {
  std::vector<Scaled<R>> j;
  regular_values(order_count, argument, j);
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
  const R sign = second_kind ? R(-1) : R(1);
  for (int n = 1; n <= order_count; ++n) {
    radial[static_cast<std::size_t>(n - 1)] = {
        j[static_cast<std::size_t>(n)],
        multiply(y[static_cast<std::size_t>(n)], sign)};
    radial_two[static_cast<std::size_t>(n - 1)] = {
        divide(subtract(multiply(j[static_cast<std::size_t>(n - 1)], R(n + 1)),
                        multiply(j[static_cast<std::size_t>(n + 1)], R(n))),
               R(2 * n + 1)),
        multiply(divide(
                     subtract(
                         multiply(y[static_cast<std::size_t>(n - 1)], R(n + 1)),
                         multiply(y[static_cast<std::size_t>(n + 1)], R(n))),
                     R(2 * n + 1)),
                 sign)};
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
void source_spectrum(const std::vector<std::size_t> &rows, int m,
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
    const auto x = input_coordinate<R>(point,0,xyz,center,point_count,false,true);
    const auto y = input_coordinate<R>(point,1,xyz,center,point_count,false,true);
    const auto z = input_coordinate<R>(point,2,xyz,center,point_count,false,true);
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
    const ScaledComplex<R> jx = input_current<R>(point,0,current_real,current_imag,point_count,true), jy = input_current<R>(point,1,current_real,current_imag,point_count,true), jz = input_current<R>(point,2,current_real,current_imag,point_count,true);
    const ScaledComplex<R> jr = add(
        add(multiply(jx, st * cp), multiply(jy, st * sp)), multiply(jz, ct));
    const ScaledComplex<R> jt = add(
        add(multiply(jx, ct * cp), multiply(jy, ct * sp)), multiply(jz, -st));
    const ScaledComplex<R> jp = add(multiply(jx, -sp), multiply(jy, cp));
    const Complex<R> phase = unit_power(Complex<R>{cp, -sp}, m);
    const Scaled<R> weight = input_scaled<R>(6*point_count+point,false,weights[point]);
    jr_sum = add(jr_sum, multiply(multiply(jr, phase), weight));
    jt_sum = add(jt_sum, multiply(multiply(jt, phase), weight));
    jp_sum = add(jp_sum, multiply(multiply(jp, phase), weight));
  }
}

template <class R>
void project_mode(int order_count, int mode_index, int internal_m,
                  const Rings &rings, const double *xyz,
                  const double *current_real, const double *current_imag,
                  const double *weights, const double *center,
                  std::size_t source_count, const Scaled<R> &wave_number,
                  const Scaled<R> &impedance, bool second_kind, ScaledComplex<R> q1_factor,
                  ScaledComplex<R> q2_factor, int mode_count,
                  std::vector<ScaledComplex<R>> &q1,
                  std::vector<ScaledComplex<R>> &q2) {
  const int absolute_m = std::abs(internal_m);
  for (const auto &rows : rings.rows) {
    ScaledComplex<R> jr, jt, jp;
    Scaled<R> radius; R sine(0), cosine(1);
    source_spectrum(rows, internal_m, xyz, current_real, current_imag, weights,
                    center, source_count, jr, jt, jp, radius, sine, cosine);
    std::vector<ScaledComplex<R>> radial, radial_two;
    std::vector<Scaled<R>> p, d;
    const R argument = unscale(multiply(wave_number,radius));
    hankel_radial(order_count, argument, second_kind, radial, radial_two);
    angular(order_count, absolute_m, sine, cosine, p, d);
    for (int n = std::max(1, absolute_m); n <= order_count; ++n) {
      const Scaled<R> v = Ops<R>::value(sine) == 0.0
                              ? (absolute_m == 1
                                     ? multiply(d[static_cast<std::size_t>(n)],
                                                Ops<R>::value(cosine) >= 0.0
                                                    ? R(internal_m)
                                                    : R(-internal_m))
                                     : Scaled<R>())
                              : multiply(p[static_cast<std::size_t>(n)],
                                         R(internal_m) / sine);
      const auto first = add(
          multiply(multiply(jt, v), Complex<R>{R(0), R(-1)}),
          negate(multiply(jp, d[static_cast<std::size_t>(n)])));
      const std::size_t index = static_cast<std::size_t>(
          mode_index + mode_count * (n - 1));
      q1[index] = add(q1[index],
                      multiply(first, radial[static_cast<std::size_t>(n - 1)]));
      const auto radial_current = multiply(
          multiply(jr, p[static_cast<std::size_t>(n)]),
          R(n * (n + 1)) / argument);
      const auto second_tangent = add(
          multiply(jt, d[static_cast<std::size_t>(n)]),
          multiply(multiply(jp, v), Complex<R>{R(0), R(-1)}));
      q2[index] = add(
          q2[index],
          add(multiply(radial_current,
                       radial[static_cast<std::size_t>(n - 1)]),
              multiply(second_tangent,
                       radial_two[static_cast<std::size_t>(n - 1)])));
    }
  }
  for (int n = std::max(1, absolute_m); n <= order_count; ++n) {
    R alpha = R(1) /
              sqrt(R(2) * Ops<R>::pi() * R(n) * R(n + 1));
    if (internal_m > 0 && (internal_m & 1))
      alpha = -alpha;
    const auto scale = multiply(multiply(wave_number,root(impedance)),-alpha);
    const std::size_t index = static_cast<std::size_t>(
        mode_index + mode_count * (n - 1));
    q1[index] = multiply(multiply(q1[index], scale), q1_factor);
    q2[index] = multiply(multiply(q2[index], scale), q2_factor);
  }
}

template <class R>
void evaluate_target(int order_count, std::size_t point,
                     const double *target, const double *center,
                     std::size_t target_count, const double *input_m,
                     int mode_count, const Scaled<R> &wave_number, const Scaled<R> &impedance,
                     const std::vector<ScaledComplex<R>> &q1,
                     const std::vector<ScaledComplex<R>> &q2, double *e_real,
                     double *e_imag, double *h_real, double *h_imag) {
  const auto x = input_coordinate<R>(point,0,target,center,target_count,true,true);
  const auto y = input_coordinate<R>(point,1,target,center,target_count,true,true);
  const auto z = input_coordinate<R>(point,2,target,center,target_count,true,true);
  const auto rho = root(add(multiply(x,x),multiply(y,y)));
  const auto radius = root(add(multiply(rho,rho),multiply(z,z)));
  const R sine = unscale(divide(rho,radius)), cosine = unscale(divide(z,radius));
  const R cp = rho.zero() ? R(1) : unscale(divide(x,rho));
  const R sp = rho.zero() ? R(0) : unscale(divide(y,rho));
  std::vector<Scaled<R>> radial, radial_two;
  regular_radial(order_count, unscale(multiply(wave_number,radius)), radial, radial_two);
  ScaledComplex<R> er{}, et{}, ep{}, hr{}, ht{}, hp{};
  for (int mode_index = 0; mode_index < mode_count; ++mode_index) {
    const int m = -static_cast<int>(input_m[mode_index]);
    const int absolute_m = std::abs(m);
    const Complex<R> phase = unit_power(Complex<R>{cp, sp}, m);
    std::vector<Scaled<R>> p, d;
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
      R alpha = R(1) /
                sqrt(R(2) * Ops<R>::pi() * R(n) * R(n + 1));
      if (m > 0 && (m & 1))
        alpha = -alpha;
      const std::size_t index = static_cast<std::size_t>(
          mode_index + mode_count * (n - 1));
      const auto first = q1[index];
      const auto second = q2[index];
      const Scaled<R> beta = multiply(
          radial[static_cast<std::size_t>(n - 1)],
          R(n * (n + 1)) / (unscale(multiply(wave_number,radius))));
      const auto phase_alpha = multiply(scaled(phase), alpha);
      er = add(er, multiply(multiply(phase_alpha, beta),
                            multiply(second, p[static_cast<std::size_t>(n)])));
      hr = add(hr, multiply(multiply(phase_alpha, beta),
                            multiply(first, p[static_cast<std::size_t>(n)])));
      const auto iv_first = multiply(multiply(first, v),
                                     Complex<R>{R(0), R(1)});
      const auto iv_second = multiply(multiply(second, v),
                                      Complex<R>{R(0), R(1)});
      et = add(et, multiply(phase_alpha,
                            add(multiply(iv_first,
                                         radial[static_cast<std::size_t>(n - 1)]),
                                multiply(multiply(second,
                                                  d[static_cast<std::size_t>(n)]),
                                         radial_two[static_cast<std::size_t>(n - 1)]))));
      ep = add(ep, multiply(phase_alpha,
                            add(negate(multiply(multiply(first,
                                                        d[static_cast<std::size_t>(n)]),
                                               radial[static_cast<std::size_t>(n - 1)])),
                                multiply(iv_second,
                                         radial_two[static_cast<std::size_t>(n - 1)]))));
      ht = add(ht, multiply(phase_alpha,
                            add(multiply(iv_second,
                                         radial[static_cast<std::size_t>(n - 1)]),
                                multiply(multiply(first,
                                                  d[static_cast<std::size_t>(n)]),
                                         radial_two[static_cast<std::size_t>(n - 1)]))));
      hp = add(hp, multiply(phase_alpha,
                            add(negate(multiply(multiply(second,
                                                        d[static_cast<std::size_t>(n)]),
                                               radial[static_cast<std::size_t>(n - 1)])),
                                multiply(iv_first,
                                         radial_two[static_cast<std::size_t>(n - 1)]))));
    }
  }
  const auto e_scale = multiply(wave_number,root(impedance));
  const ScaledComplex<R> h_scale{Scaled<R>(),negate(divide(wave_number,root(impedance)))};
  er = multiply(er, e_scale);
  et = multiply(et, e_scale);
  ep = multiply(ep, e_scale);
  hr = multiply(hr, h_scale);
  ht = multiply(ht, h_scale);
  hp = multiply(hp, h_scale);
  const auto ex = add(add(multiply(er, sine * cp), multiply(et, cosine * cp)),
                      multiply(ep, -sp));
  const auto ey = add(add(multiply(er, sine * sp), multiply(et, cosine * sp)),
                      multiply(ep, cp));
  const auto ez = add(multiply(er, cosine), multiply(et, -sine));
  const auto hx = add(add(multiply(hr, sine * cp), multiply(ht, cosine * cp)),
                      multiply(hp, -sp));
  const auto hy = add(add(multiply(hr, sine * sp), multiply(ht, cosine * sp)),
                      multiply(hp, cp));
  const auto hz = add(multiply(hr, cosine), multiply(ht, -sine));
  const ScaledComplex<R> electric[3] = {ex, ey, ez};
  const ScaledComplex<R> magnetic[3] = {hx, hy, hz};
  for (int component = 0; component < 3; ++component) {
    const std::size_t index = point + target_count * component;
    e_real[index] = output(electric[component].real);
    e_imag[index] = -output(electric[component].imag);
    h_real[index] = output(magnetic[component].real);
    h_imag[index] = -output(magnetic[component].imag);
    if (electric_output.real_limbs) {
      store_precision_value(electric[component].real,index,3*target_count,
          electric_output.real_limbs,electric_output.real_exponents);
      store_precision_value(negate(electric[component].imag),index,3*target_count,
          electric_output.imag_limbs,electric_output.imag_exponents);
      store_precision_value(magnetic[component].real,index,3*target_count,
          magnetic_output.real_limbs,magnetic_output.real_exponents);
      store_precision_value(negate(magnetic[component].imag),index,3*target_count,
          magnetic_output.imag_limbs,magnetic_output.imag_exponents);
    }
  }
}

template <class R>
void solve(int order_count, const double *source_xyz,
           const double *current_real, const double *current_imag,
           const double *weights, const double *ring_id,
           std::size_t source_count, const double *target_xyz,
           std::size_t target_count, const double *center,
           const double *input_m, int mode_count, bool second_kind,
           Complex<R> q1_factor, Complex<R> q2_factor, double wave_number,
           double impedance, double *e_real, double *e_imag, double *h_real,
           double *h_imag, double *q1_real, double *q1_imag, double *q2_real,
           double *q2_imag, double *q1_real_limbs = nullptr,
           std::int64_t *q1_real_exponents = nullptr,
           double *q1_imag_limbs = nullptr,
           std::int64_t *q1_imag_exponents = nullptr,
           double *q2_real_limbs = nullptr,
           std::int64_t *q2_real_exponents = nullptr,
           double *q2_imag_limbs = nullptr,
           std::int64_t *q2_imag_exponents = nullptr,
           bool parallel = true, int requested_threads = 0) {
  auto precise_q1=scaled(q1_factor), precise_q2=scaled(q2_factor);
  if (precise_input.data) {
    const auto a=input_scaled<R>(precise_input.physics()+2,false);
    const auto b=input_scaled<R>(precise_input.physics()+2,true);
    const auto c=input_scaled<R>(precise_input.physics()+3,false);
    const auto d=input_scaled<R>(precise_input.physics()+3,true);
    precise_q1={a,b};
    precise_q2={c,d};
  }
  int thread_capacity=1;
#ifdef _OPENMP
  thread_capacity=omp_get_max_threads();
#endif
  if (requested_threads > 0) thread_capacity=requested_threads;
  if (!parallel) thread_capacity=1;
  last_projection_workers.assign(static_cast<std::size_t>(thread_capacity),0);
  last_target_workers.assign(static_cast<std::size_t>(thread_capacity),0);
  const Rings rings = group_rings(ring_id, source_count);
  std::vector<ScaledComplex<R>> q1(
      static_cast<std::size_t>(mode_count * order_count));
  std::vector<ScaledComplex<R>> q2(
      static_cast<std::size_t>(mode_count * order_count));
#pragma omp parallel if (parallel && thread_capacity > 1) num_threads(thread_capacity)
  {
#pragma omp for schedule(dynamic, 1)
  for (int mode_index = 0; mode_index < mode_count; ++mode_index) {
#ifdef _OPENMP
    last_projection_workers[omp_get_thread_num()]=1;
#else
    last_projection_workers[0]=1;
#endif
    project_mode(order_count, mode_index,
                 -static_cast<int>(input_m[mode_index]), rings, source_xyz,
                 current_real, current_imag, weights, center, source_count,
                 input_scaled<R>(precise_input.physics(),false,wave_number), input_scaled<R>(precise_input.physics()+1,false,impedance), second_kind, precise_q1,
                 precise_q2, mode_count, q1, q2);
  }
    Ops<R>::worker_cleanup();
  }
  for (int n = 1; n <= order_count; ++n)
    for (int mode_index = 0; mode_index < mode_count; ++mode_index) {
      const std::size_t index = static_cast<std::size_t>(
          mode_index + mode_count * (n - 1));
      q1_real[index] = output(q1[index].real);
      q1_imag[index] = output(q1[index].imag);
      q2_real[index] = output(q2[index].real);
      q2_imag[index] = output(q2[index].imag);
      const std::size_t value_count = static_cast<std::size_t>(
          mode_count * order_count);
      store_precision_value(q1[index].real, index, value_count,
                            q1_real_limbs, q1_real_exponents);
      store_precision_value(q1[index].imag, index, value_count,
                            q1_imag_limbs, q1_imag_exponents);
      store_precision_value(q2[index].real, index, value_count,
                            q2_real_limbs, q2_real_exponents);
      store_precision_value(q2[index].imag, index, value_count,
                            q2_imag_limbs, q2_imag_exponents);
    }
#pragma omp parallel if (parallel && thread_capacity > 1) num_threads(thread_capacity)
  {
#pragma omp for schedule(dynamic, 1)
  for (std::ptrdiff_t point = 0;
       point < static_cast<std::ptrdiff_t>(target_count); ++point) {
#ifdef _OPENMP
    last_target_workers[omp_get_thread_num()]=1;
#else
    last_target_workers[0]=1;
#endif
    evaluate_target(order_count, static_cast<std::size_t>(point), target_xyz,
                    center, target_count, input_m, mode_count, input_scaled<R>(precise_input.physics(),false,wave_number),
                    input_scaled<R>(precise_input.physics()+1,false,impedance), q1, q2, e_real, e_imag, h_real, h_imag);
  }
    Ops<R>::worker_cleanup();
  }
  last_openmp_threads_used=0;
  for (int id=0; id<thread_capacity; ++id)
    last_openmp_threads_used += last_projection_workers[id] || last_target_workers[id];
}
} // namespace drd_local_spherical_scaled
