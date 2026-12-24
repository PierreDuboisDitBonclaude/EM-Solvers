#pragma once
#include "swe_current_accelerated_wire.hpp"
#include "swe_from_currents_scaled_native_core.hpp"
#include <chrono>
#include <stdexcept>

namespace drd_current_accelerated {
using namespace drd_swe_project_qd;
using Clock = std::chrono::steady_clock;
inline double elapsed(Clock::time_point t) {
  return std::chrono::duration<double>(Clock::now() - t).count();
}

template <class R> struct Point {
  Scaled<R> xyz[3], radius;
  R st, ct, cp, sp;
  ScaledComplex<R> j[3];
};
template <class R> struct Spectrum {
  ScaledComplex<R> j[3];
};
template <class R> struct Coefficient {
  R a, b, alpha;
};

template <class R>
void angular_cached(int N, int am, const R &st, const R &ct, const Coefficient<R> *coeff,
                    std::vector<Scaled<R>> &p, std::vector<Scaled<R>> &d) {
  p.resize(N + 1);
  d.resize(N + 1);
  Scaled<R> pp(R(1) / sqrt(R(2))), dd;
  for (int m = 1; m <= am; ++m) {
    const R f = sqrt(R(2 * m + 1) / R(2 * m));
    const auto nextp = multiply(pp, f * st),
               nextd = multiply(add(multiply(pp, ct), multiply(dd, st)), f);
    pp = nextp;
    dd = nextd;
  }
  p[am] = pp;
  d[am] = dd;
  if (am == N)
    return;
  const R f = sqrt(R(2 * am + 3));
  p[am + 1] = multiply(pp, f * ct);
  d[am + 1] = multiply(add(multiply(pp, -st), multiply(dd, ct)), f);
  for (int n = am + 2; n <= N; ++n) {
    const auto &c = coeff[n - 1];
    p[n] = subtract(multiply(p[n - 1], c.a * ct), multiply(p[n - 2], c.b));
    d[n] = subtract(multiply(add(multiply(p[n - 1], -st), multiply(d[n - 1], ct)), c.a),
                    multiply(d[n - 2], c.b));
  }
}

template <class R> Point<R> point(std::size_t i, std::size_t count, bool currents) {
  Point<R> p{};
  for (int c = 0; c < 3; ++c)
    p.xyz[c] = input_coordinate<R>(i, c, nullptr, nullptr, count, false, false);
  const auto rho = root(add(multiply(p.xyz[0], p.xyz[0]), multiply(p.xyz[1], p.xyz[1])));
  p.radius = root(add(multiply(rho, rho), multiply(p.xyz[2], p.xyz[2])));
  if (p.radius.zero())
    return p;
  p.st = unscale(divide(rho, p.radius));
  p.ct = unscale(divide(p.xyz[2], p.radius));
  p.cp = rho.zero() ? R(1) : unscale(divide(p.xyz[0], rho));
  p.sp = rho.zero() ? R(0) : unscale(divide(p.xyz[1], rho));
  if (!currents)
    return p;
  const auto x = input_current<R>(i, 0, nullptr, nullptr, count, false);
  const auto y = input_current<R>(i, 1, nullptr, nullptr, count, false);
  const auto z = input_current<R>(i, 2, nullptr, nullptr, count, false);
  p.j[0] = add(add(multiply(x, p.st * p.cp), multiply(y, p.st * p.sp)), multiply(z, p.ct));
  p.j[1] = add(add(multiply(x, p.ct * p.cp), multiply(y, p.ct * p.sp)), multiply(z, -p.st));
  p.j[2] = add(multiply(x, -p.sp), multiply(y, p.cp));
  const auto weight = input_scaled<R>(6 * count + i, false);
  for (auto &component : p.j)
    component = multiply(component, weight);
  return p;
}

template <class R>
Spectrum<R> spectrum(const std::vector<Point<R>> &p, const SWECurrentRequest &r, std::size_t ring,
                     int m) {
  Spectrum<R> s{};
  if (!swe_ring_resolves_mode(m, r.starts[ring + 1] - r.starts[ring]))
    return s;
  for (auto i = r.starts[ring]; i < r.starts[ring + 1]; ++i) {
    const auto phase = unit_power(Complex<R>{p[i].cp, -p[i].sp}, m);
    for (int c = 0; c < 3; ++c)
      s.j[c] = add(s.j[c], multiply(p[i].j[c], phase));
  }
  return s;
}

template <class R> void run(const SWECurrentRequest &r, SWECurrentOutput &o) {
  const auto begin = Clock::now();
  precise_input = CurrentTransport(r.wire);
  int workers = 1;
#ifdef _OPENMP
  workers = r.workers > 0 ? r.workers : omp_get_max_threads();
#endif
  std::vector<Point<R>> points(r.points);
#pragma omp parallel for num_threads(workers) schedule(static)
  for (long long i = 0; i < static_cast<long long>(r.points); ++i)
    points[i] = point<R>(i, r.points, r.action != 0);
  if (r.action == 0) {
    long long largest = std::numeric_limits<long long>::min();
    const auto k = input_scaled<R>(precise_input.physics(), false);
    for (const auto &p : points) {
      long long lo = std::numeric_limits<long long>::max(),
                hi = std::numeric_limits<long long>::min();
      for (const auto &v : p.xyz)
        if (!v.zero()) {
          lo = std::min(lo, v.exponent);
          hi = std::max(hi, v.exponent);
        }
      if (p.radius.zero())
        continue;
      if (hi - lo > 398)
        throw std::runtime_error(
            "Fixed-precision direction components exceed 398 binary exponents.");
      largest = std::max(largest, hi);
      const auto kr = multiply(k, p.radius);
      if (kr.exponent < -399 || kr.exponent > 40)
        throw std::runtime_error("Fixed-precision radial argument outside supported range.");
    }
    const long long shift =
        largest != std::numeric_limits<long long>::min() && std::abs(largest) > 256 ? largest : 0;
    for (std::size_t i = 0; i < r.points; ++i)
      for (int c = 0; c < 3; ++c) {
        const auto &v = points[i].xyz[c];
        if (!v.zero() && largest - v.exponent > 450)
          throw std::runtime_error("Relative geometry exceeds supported exponent span.");
        o.geometry[i + r.points * c] =
            v.zero() ? 0 : Ops<R>::value(Ops<R>::scale2(v.mantissa, v.exponent - shift));
      }
    o.shift = static_cast<double>(shift);
    o.seconds = elapsed(begin);
    o.workers_used = workers;
    return;
  }
  o.preparation_seconds = elapsed(begin);
  auto started = Clock::now();
  const std::size_t spectral_count = r.rings * r.modes;
  std::vector<Spectrum<R>> spectra(spectral_count);
#pragma omp parallel for num_threads(workers) schedule(static)
  for (long long j = 0; j < static_cast<long long>(spectral_count); ++j)
    spectra[j] = spectrum(points, r, j % r.rings, static_cast<int>(r.m[j / r.rings]));
  o.spectrum_seconds = elapsed(started);
  o.workers_used = workers;
  if (r.action == 1) {
    std::vector<Scaled<R>> energies(r.modes);
#pragma omp parallel for num_threads(workers) schedule(static)
    for (long long mi = 0; mi < static_cast<long long>(r.modes); ++mi)
      for (std::size_t ri = 0; ri < r.rings; ++ri)
        for (const auto &v : spectra[ri + r.rings * mi].j)
          energies[mi] = add(energies[mi], add(multiply(v.real, v.real), multiply(v.imag, v.imag)));
    long long largest = std::numeric_limits<long long>::min();
    for (const auto &v : energies)
      if (!v.zero())
        largest = std::max(largest, v.exponent);
    for (std::size_t mi = 0; mi < r.modes; ++mi) {
      const auto &v = energies[mi];
      const long long difference = v.zero() ? 0 : v.exponent - largest;
      o.energy[mi] = v.zero() || difference < -1075
                         ? 0
                         : Ops<R>::value(Ops<R>::scale2(v.mantissa, difference));
    }
    o.seconds = elapsed(begin);
    return;
  }
  started = Clock::now();
  const std::size_t values = r.modes * r.N;
  std::vector<Coefficient<R>> coefficients(values);
#pragma omp parallel for num_threads(workers) schedule(static)
  for (long long i = 0; i < static_cast<long long>(values); ++i) {
    const int mi = static_cast<int>(i / r.N), n = static_cast<int>(i % r.N) + 1,
              m = static_cast<int>(r.m[mi]), am = std::abs(m);
    auto &v = coefficients[i];
    v.alpha = R(1) / sqrt(R(2) * Ops<R>::pi() * R(n) * R(n + 1));
    if (m > 0 && (m & 1))
      v.alpha = -v.alpha;
    if (n >= am + 2) {
      const R den = R(n) * R(n) - R(am) * R(am);
      v.a = sqrt((R(4) * R(n) * R(n) - R(1)) / den);
      v.b = sqrt((R(2 * n + 1) * (R(n - 1) * R(n - 1) - R(am) * R(am))) / (R(2 * n - 3) * den));
    }
  }
  std::vector<ScaledComplex<R>> q1(values), q2(values);
  // Fixed ring tiles keep reduction order independent of the CPU thread count.
  const int tile = 8;
  const std::size_t bytes_per_ring = 3 * std::size_t(r.N) * sizeof(Scaled<R>) +
                                     (2 * values * sizeof(ScaledComplex<R>) + tile - 1) / tile;
  const std::size_t memory_limit = 512ULL * 1024 * 1024;
  int batch = std::min<int>(
      r.ring_batch,
      std::max<std::size_t>(tile, memory_limit / std::max<std::size_t>(1, bytes_per_ring)));
  batch = std::max(tile, (batch / tile) * tile);
  batch = std::min<std::size_t>(batch, ((r.rings + tile - 1) / tile) * tile);
  o.batch_used = batch;
  const auto k = input_scaled<R>(precise_input.physics(), false);
  const auto common =
      negate(multiply(k, root(input_scaled<R>(precise_input.physics() + 1, false))));
  for (std::size_t base = 0; base < r.rings; base += batch) {
    const int count = static_cast<int>(std::min<std::size_t>(batch, r.rings - base)),
              tiles = (count + tile - 1) / tile;
    std::vector<std::vector<Scaled<R>>> radial(count), radial_two(count), radial_beta(count);
#pragma omp parallel for num_threads(workers) schedule(static)
    for (int ri = 0; ri < count; ++ri) {
      const R argument = unscale(multiply(k, points[r.starts[base + ri]].radius));
      regular_radial(r.N, argument, radial[ri], radial_two[ri]);
      radial_beta[ri].resize(r.N);
      for (int n = 1; n <= r.N; ++n)
        radial_beta[ri][n - 1] = multiply(radial[ri][n - 1], (R(n) * R(n + 1)) / argument);
    }
    std::vector<ScaledComplex<R>> partial1(values * tiles), partial2(values * tiles);
#pragma omp parallel for num_threads(workers) schedule(dynamic, 1)
    for (long long task = 0; task < static_cast<long long>(r.modes) * tiles; ++task) {
      const int mi = static_cast<int>(task / tiles), ti = static_cast<int>(task % tiles),
                m = static_cast<int>(r.m[mi]), am = std::abs(m);
      for (int ri = ti * tile; ri < std::min(count, (ti + 1) * tile); ++ri) {
        const auto &p0 = points[r.starts[base + ri]];
        const auto &s = spectra[base + ri + r.rings * mi];
        std::vector<Scaled<R>> p, d;
        angular_cached(r.N, am, p0.st, p0.ct, coefficients.data() + std::size_t(mi) * r.N, p, d);
        const R m_over_sine = Ops<R>::value(p0.st) == 0 ? R(0) : R(m) / p0.st;
        for (int n = std::max(1, am); n <= r.N; ++n) {
          const auto v = Ops<R>::value(p0.st) == 0.0
                             ? (am == 1 ? multiply(d[n], Ops<R>::value(p0.ct) >= 0 ? R(m) : R(-m))
                                        : Scaled<R>())
                             : multiply(p[n], m_over_sine);
          const auto first = add(multiply(multiply(s.j[1], v), Complex<R>{R(0), R(-1)}),
                                 negate(multiply(s.j[2], d[n])));
          const auto second =
              add(multiply(s.j[1], d[n]), multiply(multiply(s.j[2], v), Complex<R>{R(0), R(-1)}));
          const auto beta = radial_beta[ri][n - 1];
          const std::size_t index = mi + r.modes * (n - 1) + values * ti;
          partial1[index] = add(partial1[index], multiply(first, radial[ri][n - 1]));
          partial2[index] = add(partial2[index], add(multiply(multiply(s.j[0], p[n]), beta),
                                                     multiply(second, radial_two[ri][n - 1])));
        }
      }
    }
#pragma omp parallel for num_threads(workers) schedule(static)
    for (long long i = 0; i < static_cast<long long>(values); ++i)
      for (int ti = 0; ti < tiles; ++ti) {
        q1[i] = add(q1[i], partial1[i + values * ti]);
        q2[i] = add(q2[i], partial2[i + values * ti]);
      }
  }
#pragma omp parallel for num_threads(workers) schedule(static)
  for (long long i = 0; i < static_cast<long long>(values); ++i) {
    const int mi = static_cast<int>(i % r.modes), n = static_cast<int>(i / r.modes) + 1,
              m = static_cast<int>(r.m[mi]);
    const R alpha = coefficients[std::size_t(mi) * r.N + n - 1].alpha;
    const auto scale = multiply(common, alpha);
    const auto a = multiply(q1[i], scale), b = multiply(q2[i], scale);
    o.q1r[i] = output(a.real);
    o.q1i[i] = output(a.imag);
    o.q2r[i] = output(b.real);
    o.q2i[i] = output(b.imag);
    store_precision_value(a.real, i, values, o.q1rl, o.q1re);
    store_precision_value(a.imag, i, values, o.q1il, o.q1ie);
    store_precision_value(b.real, i, values, o.q2rl, o.q2re);
    store_precision_value(b.imag, i, values, o.q2il, o.q2ie);
  }
  o.projection_seconds = elapsed(started);
  o.seconds = elapsed(begin);
}
} // namespace drd_current_accelerated
