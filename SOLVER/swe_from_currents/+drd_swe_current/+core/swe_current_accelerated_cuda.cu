#include "swe_current_accelerated_wire.hpp"
#include "swe_from_currents_cuda_precision_backend.cu"
#include <algorithm>
#include <chrono>
#include <climits>
#include <stdexcept>
#include <vector>

namespace accelerated_current {
using namespace drd_swe_cuda;
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point t) {
  return std::chrono::duration<double>(Clock::now() - t).count();
}
void check(cudaError_t e) {
  if (e != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(e));
}
template <class T> void allocate(DeviceBuffer<T> &b, std::size_t n) {
  if (!b.allocate(n))
    throw std::runtime_error("Accelerated current GPU allocation failed.");
}
template <class T> void upload(DeviceBuffer<T> &b, const T *p, std::size_t n) {
  allocate(b, n);
  check(cudaMemcpy(b.data, p, n * sizeof(T), cudaMemcpyHostToDevice));
}
template <class T> void download(T *p, const T *d, std::size_t n) {
  check(cudaMemcpy(p, d, n * sizeof(T), cudaMemcpyDeviceToHost));
}
template <int L> struct Point {
  S<L> xyz[3], radius;
  X<L> st, ct, cp, sp;
  C<L> j[3];
};
template <int L> struct Spectrum {
  C<L> j[3];
};
template <int L> struct Coefficient {
  X<L> a, b, alpha;
};

template <int L>
__global__ void prepare_points(std::size_t count, Point<L> *points, bool currents, int *bad,
                               long long *exponents) {
  const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  Point<L> p{};
  long long lo = LLONG_MAX, hi = LLONG_MIN;
  for (int c = 0; c < 3; ++c) {
    p.xyz[c] = input_xyz<L>(i, c, count, false, false);
    const auto v = p.xyz[c];
    if (xvisible(v.m) != 0) {
      lo = lo < v.e ? lo : v.e;
      hi = hi > v.e ? hi : v.e;
    }
    exponents[i + count * c] = xvisible(v.m) == 0 ? LLONG_MIN : v.e;
  }
  const auto rho = sroot(sadd(smul(p.xyz[0], p.xyz[0]), smul(p.xyz[1], p.xyz[1])));
  p.radius = sroot(sadd(smul(rho, rho), smul(p.xyz[2], p.xyz[2])));
  if (xvisible(p.radius.m) == 0) {
    points[i] = p;
    return;
  }
  const auto kr = smul(input_s<L>(wire_physics()), p.radius);
  if (hi - lo > 398 || kr.e < -399 || kr.e > 40)
    atomicExch(bad, 1);
  p.st = sunscale(sdiv(rho, p.radius));
  p.ct = sunscale(sdiv(p.xyz[2], p.radius));
  p.cp = xvisible(rho.m) == 0 ? xfrom<L>(1) : sunscale(sdiv(p.xyz[0], rho));
  p.sp = xvisible(rho.m) == 0 ? xzero<L>() : sunscale(sdiv(p.xyz[1], rho));
  if (currents) {
    const auto x = input_j<L>(i, 0, false), y = input_j<L>(i, 1, false),
               z = input_j<L>(i, 2, false);
    p.j[0] = cadd(cadd(cmulx(x, xmul(p.st, p.cp)), cmulx(y, xmul(p.st, p.sp))), cmulx(z, p.ct));
    p.j[1] =
        cadd(cadd(cmulx(x, xmul(p.ct, p.cp)), cmulx(y, xmul(p.ct, p.sp))), cmulx(z, xneg(p.st)));
    p.j[2] = cadd(cmulx(x, xneg(p.sp)), cmulx(y, p.cp));
    const auto weight = input_s<L>(6 * count + i);
    for (int c = 0; c < 3; ++c)
      p.j[c] = cmuls(p.j[c], weight);
  }
  points[i] = p;
}
template <int L>
__global__ void geometry_view(const Point<L> *p, std::size_t count, long long shift, double *out) {
  const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count * 3)
    return;
  auto v = p[i % count].xyz[i / count];
  v.e -= shift;
  out[i] = svisible(v);
}
template <int L>
__global__ void spectra_kernel(const Point<L> *p, const std::int64_t *starts, std::size_t rings,
                               std::size_t modes, const double *m, Spectrum<L> *spectra) {
  const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= rings * modes)
    return;
  const auto ri = index % rings, mi = index / rings;
  Spectrum<L> s{};
  const int mode = int(m[mi]);
  if (!swe_ring_resolves_mode(mode, starts[ri + 1] - starts[ri])) {
    spectra[index] = s;
    return;
  }
  for (auto i = starts[ri]; i < starts[ri + 1]; ++i) {
    const auto phase = cpow(cfromxy(p[i].cp, xneg(p[i].sp)), mode);
    for (int c = 0; c < 3; ++c)
      s.j[c] = cadd(s.j[c], cmul(p[i].j[c], phase));
  }
  spectra[index] = s;
}
template <int L>
__global__ void energy_kernel(const S<L> *s, std::size_t tiles, std::size_t modes, S<L> *out) {
  const int mi = blockIdx.x * blockDim.x + threadIdx.x;
  if (mi >= modes)
    return;
  auto sum = szero<L>();
  for (std::size_t ti = 0; ti < tiles; ++ti)
    sum = sadd(sum, s[ti + tiles * mi]);
  out[mi] = sum;
}
template <int L>
__global__ void coefficient_kernel(int N, std::size_t modes, const double *m, Coefficient<L> *out) {
  const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= modes * N)
    return;
  const int mi = int(i / N), n = int(i % N) + 1, am = abs(int(m[mi]));
  Coefficient<L> v{};
  v.alpha = alpha_value<L>(n, int(m[mi]));
  if (n >= am + 2) {
    const auto nn = xfrom<L>(n), mm = xfrom<L>(am), nm = xfrom<L>(n - 1);
    const auto den = xsub(xmul(nn, nn), xmul(mm, mm));
    v.a = xsqrt(xdiv(xsub(xscale(xmul(nn, nn), 4), xfrom<L>(1)), den));
    v.b = xsqrt(xdiv(xmul(xfrom<L>(2 * n + 1), xsub(xmul(nm, nm), xmul(mm, mm))),
                     xmul(xfrom<L>(2 * n - 3), den)));
  }
  out[i] = v;
}
template <int L>
__global__ void radial_kernel(int N, int count, std::size_t base, const Point<L> *p,
                              const std::int64_t *starts, S<L> *j) {
  const int ri = blockIdx.x * blockDim.x + threadIdx.x;
  if (ri >= count)
    return;
  const auto argument = sunscale(smul(input_s<L>(wire_physics()), p[starts[base + ri]].radius));
  X<L> si, co;
  xsincos(argument, si, co);
  const auto j0 = sfromx(xdiv(si, argument));
  j[ri] = j0;
  j[ri + count] = sfromx(xsub(xdiv(si, xmul(argument, argument)), xdiv(co, argument)));
  if (xvisible(argument) > N + 20.) {
    for (int n = 1; n <= N; ++n)
      j[ri + std::size_t(count) * (n + 1)] =
          ssub(smulx(j[ri + std::size_t(count) * n], xdiv(xfrom<L>(2 * n + 1), argument)),
               j[ri + std::size_t(count) * (n - 1)]);
    return;
  }
  const int highest = N + 1, pa = 53 * L + 16 > 96 ? 53 * L + 16 : 96,
            pb = int(1.5 * sqrt(double(N + 1)) + 16);
  const int limit = highest + (pa > pb ? pa : pb);
  auto next = szero<L>(), current = sfromx(xfrom<L>(1));
  for (int n = limit; n >= 1; --n) {
    const auto previous = ssub(smulx(current, xdiv(xfrom<L>(2 * n + 1), argument)), next);
    if (n - 1 <= highest)
      j[ri + std::size_t(count) * (n - 1)] = previous;
    next = current;
    current = previous;
  }
  const auto norm = sdiv(j0, j[ri]);
  for (int n = 0; n <= highest; ++n)
    j[ri + std::size_t(count) * n] = smul(j[ri + std::size_t(count) * n], norm);
}
template <int L> __device__ S<L> shuffle(S<L> v, int delta) {
  for (int c = 0; c < L; ++c)
    v.m.v[c] = __shfl_down_sync(0xffffffff, v.m.v[c], delta);
  v.e = __shfl_down_sync(0xffffffff, v.e, delta);
  return v;
}
template <int L> __device__ C<L> warp_sum(C<L> v) {
  for (int delta = 16; delta > 0; delta /= 2) {
    C<L> other{shuffle(v.r, delta), shuffle(v.i, delta)};
    if (threadIdx.x + delta < 32)
      v = cadd(v, other);
  }
  return v;
}

template <int L>
__global__ void energy_tiles(const Spectrum<L> *s, std::size_t rings, S<L> *partial) {
  const std::size_t ri = blockIdx.x * 32 + threadIdx.x, mi = blockIdx.y;
  auto sum = szero<L>();
  if (ri < rings)
    for (int c = 0; c < 3; ++c) {
      const auto v = s[ri + rings * mi].j[c];
      sum = sadd(sum, sadd(smul(v.r, v.r), smul(v.i, v.i)));
    }
  const auto reduced = warp_sum(C<L>{sum, szero<L>()});
  if (threadIdx.x == 0)
    partial[blockIdx.x + ((rings + 31) / 32) * mi] = reduced.r;
}
template <int L>
__global__ void radial_factors(int N, int count, std::size_t base, const Point<L> *p,
                               const std::int64_t *starts, const S<L> *radial, S<L> *second,
                               S<L> *beta) {
  const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= std::size_t(count) * N)
    return;
  const int ri = int(i % count), n = int(i / count) + 1;
  const auto argument = sunscale(smul(input_s<L>(wire_physics()), p[starts[base + ri]].radius));
  second[i] = sdivx(ssub(smulx(radial[ri + std::size_t(count) * (n - 1)], xfrom<L>(n + 1)),
                         smulx(radial[ri + std::size_t(count) * (n + 1)], xfrom<L>(n))),
                    xfrom<L>(2 * n + 1));
  beta[i] = smulx(radial[ri + std::size_t(count) * n],
                  xdiv(xmul(xfrom<L>(n), xfrom<L>(n + 1)), argument));
}

template <int L>
__global__ void
projection_tiles(int N, int count, std::size_t base, std::size_t rings, std::size_t modes,
                 const Point<L> *p, const std::int64_t *starts, const double *m,
                 const Spectrum<L> *spectra, const Coefficient<L> *coeff, const S<L> *radial,
                 const S<L> *radial_two, const S<L> *radial_beta, C<L> *partial1, C<L> *partial2) {
  const int ri = blockIdx.x * 32 + threadIdx.x, mi = blockIdx.y, am = abs(int(m[mi]));
  const bool active = ri < count;
  X<L> st = xzero<L>(), ct = xfrom<L>(1);
  Spectrum<L> s{};
  if (active) {
    const auto &point = p[starts[base + ri]];
    st = point.st;
    ct = point.ct;
    s = spectra[base + ri + rings * mi];
  }
  auto previous_p = sfromx(xdiv(xfrom<L>(1), xsqrt(xfrom<L>(2)))), previous_d = szero<L>();
  for (int order = 1; order <= am; ++order) {
    const auto factor = xsqrt(xdiv(xfrom<L>(2 * order + 1), xfrom<L>(2 * order)));
    const auto pp = smulx(previous_p, xmul(factor, st)),
               dd = smulx(sadd(smulx(previous_p, ct), smulx(previous_d, st)), factor);
    previous_p = pp;
    previous_d = dd;
  }
  auto pp = previous_p, dd = previous_d;
  const auto first = xsqrt(xfrom<L>(2 * am + 3));
  const auto m_over_sine = xvisible(st) == 0 ? xzero<L>() : xdiv(xfrom<L>(m[mi]), st);
  for (int n = am; n <= N; ++n) {
    if (n == am + 1) {
      pp = smulx(previous_p, xmul(first, ct));
      dd = smulx(sadd(smulx(previous_p, xneg(st)), smulx(previous_d, ct)), first);
    } else if (n > am + 1) {
      const auto &c = coeff[std::size_t(mi) * N + n - 1];
      const auto nextp = ssub(smulx(pp, xmul(c.a, ct)), smulx(previous_p, c.b));
      const auto nextd =
          ssub(smulx(sadd(smulx(pp, xneg(st)), smulx(dd, ct)), c.a), smulx(previous_d, c.b));
      previous_p = pp;
      previous_d = dd;
      pp = nextp;
      dd = nextd;
    }
    if (n == 0)
      continue;
    C<L> a = czero<L>(), b = czero<L>();
    if (active) {
      S<L> v = szero<L>();
      if (xvisible(st) != 0)
        v = smulx(pp, m_over_sine);
      else if (am == 1)
        v = smulx(dd, xfrom<L>(xvisible(ct) < 0 ? -m[mi] : m[mi]));
      const auto j = radial[ri + std::size_t(count) * n];
      const auto j2 = radial_two[ri + std::size_t(count) * (n - 1)];
      const auto beta = radial_beta[ri + std::size_t(count) * (n - 1)];
      const auto minus_i = cfromxy(xzero<L>(), xfrom<L>(-1));
      a = cmuls(cadd(cmul(cmuls(s.j[1], v), minus_i), cneg(cmuls(s.j[2], dd))), j);
      b = cadd(cmuls(cmuls(s.j[0], pp), beta),
               cmuls(cadd(cmuls(s.j[1], dd), cmul(cmuls(s.j[2], v), minus_i)), j2));
    }
    a = warp_sum(a);
    b = warp_sum(b);
    if (threadIdx.x == 0) {
      const std::size_t index = mi + modes * (n - 1) + modes * N * blockIdx.x;
      partial1[index] = a;
      partial2[index] = b;
    }
  }
}
template <int L>
__global__ void merge_tiles(std::size_t values, int tiles, const C<L> *a, const C<L> *b, C<L> *q1,
                            C<L> *q2) {
  const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= values)
    return;
  auto x = q1[i], y = q2[i];
  for (int t = 0; t < tiles; ++t) {
    x = cadd(x, a[i + values * t]);
    y = cadd(y, b[i + values * t]);
  }
  q1[i] = x;
  q2[i] = y;
}
template <int L>
__global__ void finalize(int N, std::size_t modes, const Coefficient<L> *c, const C<L> *a,
                         const C<L> *b, double *q1r, double *q1i, double *q2r, double *q2i,
                         double *q1rl, std::int64_t *q1re, double *q1il, std::int64_t *q1ie,
                         double *q2rl, std::int64_t *q2re, double *q2il, std::int64_t *q2ie) {
  const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x, values = modes * N;
  if (i >= values)
    return;
  const auto mi = i % modes, n = i / modes;
  const auto scale =
      smulx(sneg(smul(input_s<L>(wire_physics()), sroot(input_s<L>(wire_physics() + 1)))),
            c[mi * N + n].alpha);
  const auto x = cmuls(a[i], scale), y = cmuls(b[i], scale);
  store_value(x, i, values, q1r, q1i, q1rl, reinterpret_cast<long long *>(q1re), q1il,
              reinterpret_cast<long long *>(q1ie));
  store_value(y, i, values, q2r, q2i, q2rl, reinterpret_cast<long long *>(q2re), q2il,
              reinterpret_cast<long long *>(q2ie));
}

template <int L> void run(const SWECurrentRequest &r, SWECurrentOutput &o) {
  const auto begin = Clock::now();
  DeviceBuffer<double> wire, m;
  upload(wire, r.wire, r.wire_count);
  check(cudaMemcpyToSymbol(current_wire, &wire.data, sizeof(double *)));
  DeviceBuffer<Point<L>> p;
  allocate(p, r.points);
  DeviceBuffer<int> bad;
  allocate(bad, 1);
  check(cudaMemset(bad.data, 0, sizeof(int)));
  DeviceBuffer<long long> exponents;
  allocate(exponents, 3 * r.points);
  prepare_points<L><<<int((r.points + 127) / 128), 128>>>(r.points, p.data, r.action != 0, bad.data,
                                                          exponents.data);
  check(cudaGetLastError());
  int invalid = 0;
  download(&invalid, bad.data, 1);
  if (invalid)
    throw std::runtime_error("Current geometry exceeds supported fixed-precision range.");
  if (r.action == 0) {
    std::vector<long long> e(3 * r.points);
    download(e.data(), exponents.data, e.size());
    long long largest = LLONG_MIN;
    for (auto v : e)
      largest = std::max(largest, v);
    for (auto v : e)
      if (v != LLONG_MIN && largest - v > 450)
        throw std::runtime_error("Relative geometry exceeds supported exponent span.");
    const long long shift = largest != LLONG_MIN && std::abs(largest) > 256 ? largest : 0;
    DeviceBuffer<double> out;
    allocate(out, 3 * r.points);
    geometry_view<L><<<int((3 * r.points + 127) / 128), 128>>>(p.data, r.points, shift, out.data);
    download(o.geometry, out.data, 3 * r.points);
    o.shift = double(shift);
    o.seconds = elapsed(begin);
    return;
  }
  o.preparation_seconds = elapsed(begin);
  auto started = Clock::now();
  DeviceBuffer<std::int64_t> starts;
  upload(starts, r.starts, r.rings + 1);
  upload(m, r.m, r.modes);
  DeviceBuffer<Spectrum<L>> spectra;
  allocate(spectra, r.rings * r.modes);
  spectra_kernel<L><<<int((r.rings * r.modes + 127) / 128), 128>>>(p.data, starts.data, r.rings,
                                                                   r.modes, m.data, spectra.data);
  check(cudaDeviceSynchronize());
  o.spectrum_seconds = elapsed(started);
  if (r.action == 1) {
    DeviceBuffer<S<L>> energy;
    allocate(energy, r.modes);
    if (r.modes > 65535)
      throw std::runtime_error("Too many simultaneous CUDA mode groups.");
    const auto tiles = (r.rings + 31) / 32;
    DeviceBuffer<S<L>> partial;
    allocate(partial, tiles * r.modes);
    energy_tiles<L>
        <<<dim3(unsigned(tiles), unsigned(r.modes)), 32>>>(spectra.data, r.rings, partial.data);
    energy_kernel<L><<<int((r.modes + 63) / 64), 64>>>(partial.data, tiles, r.modes, energy.data);
    std::vector<S<L>> values(r.modes);
    download(values.data(), energy.data, r.modes);
    long long largest = LLONG_MIN;
    for (const auto &v : values)
      if (v.m.v[0] != 0)
        largest = std::max(largest, v.e);
    for (std::size_t i = 0; i < r.modes; ++i) {
      double sum = 0;
      if (values[i].m.v[0] != 0 && values[i].e - largest >= -1075)
        for (int c = 0; c < L; ++c)
          sum += std::ldexp(values[i].m.v[c], int(values[i].e - largest));
      o.energy[i] = sum;
    }
    o.seconds = elapsed(begin);
    return;
  }
  started = Clock::now();
  if (r.modes > 65535)
    throw std::runtime_error("Too many simultaneous CUDA mode groups.");
  const std::size_t values = r.modes * r.N;
  DeviceBuffer<Coefficient<L>> coeff;
  allocate(coeff, values);
  coefficient_kernel<L><<<int((values + 127) / 128), 128>>>(r.N, r.modes, m.data, coeff.data);
  DeviceBuffer<C<L>> q1, q2;
  allocate(q1, values);
  allocate(q2, values);
  check(cudaMemset(q1.data, 0, values * sizeof(C<L>)));
  check(cudaMemset(q2.data, 0, values * sizeof(C<L>)));
  std::size_t free_bytes, total_bytes;
  check(cudaMemGetInfo(&free_bytes, &total_bytes));
  // Retained limb outputs must still fit after the projection scratch buffers.
  const std::size_t output_bytes = values * (4 * sizeof(double) + 8 * L * sizeof(double));
  if (free_bytes <= output_bytes)
    throw std::runtime_error("Insufficient GPU memory for precise coefficient outputs.");
  const std::size_t per_ring = (3 * r.N + 2) * sizeof(S<L>) + (2 * values * sizeof(C<L>) + 31) / 32;
  int batch = std::min<int>(
      r.ring_batch, int(((free_bytes - output_bytes) * .75) / std::max<std::size_t>(1, per_ring)));
  batch = (batch / 32) * 32;
  batch = std::min<std::size_t>(batch, ((r.rings + 31) / 32) * 32);
  if (batch < 32)
    throw std::runtime_error("Insufficient GPU memory for one precise ring tile.");
  o.batch_used = batch;
  DeviceBuffer<S<L>> radial, radial_two, radial_beta;
  allocate(radial, std::size_t(batch) * (r.N + 2));
  allocate(radial_two, std::size_t(batch) * r.N);
  allocate(radial_beta, std::size_t(batch) * r.N);
  DeviceBuffer<C<L>> pa, pb;
  allocate(pa, values * ((batch + 31) / 32));
  allocate(pb, values * ((batch + 31) / 32));
  for (std::size_t base = 0; base < r.rings; base += batch) {
    const int count = int(std::min<std::size_t>(batch, r.rings - base)), tiles = (count + 31) / 32;
    check(cudaMemset(pa.data, 0, values * tiles * sizeof(C<L>)));
    check(cudaMemset(pb.data, 0, values * tiles * sizeof(C<L>)));
    radial_kernel<L>
        <<<((count + 127) / 128), 128>>>(r.N, count, base, p.data, starts.data, radial.data);
    radial_factors<L><<<int((std::size_t(count) * r.N + 127) / 128), 128>>>(
        r.N, count, base, p.data, starts.data, radial.data, radial_two.data, radial_beta.data);
    projection_tiles<L><<<dim3(tiles, unsigned(r.modes)), 32>>>(
        r.N, count, base, r.rings, r.modes, p.data, starts.data, m.data, spectra.data, coeff.data,
        radial.data, radial_two.data, radial_beta.data, pa.data, pb.data);
    merge_tiles<L>
        <<<int((values + 127) / 128), 128>>>(values, tiles, pa.data, pb.data, q1.data, q2.data);
    check(cudaGetLastError());
  }
  DeviceBuffer<double> a, b, c, d, ar, ai, br, bi;
  DeviceBuffer<std::int64_t> are, aie, bre, bie;
  allocate(a, values);
  allocate(b, values);
  allocate(c, values);
  allocate(d, values);
  allocate(ar, values * L);
  allocate(ai, values * L);
  allocate(br, values * L);
  allocate(bi, values * L);
  allocate(are, values * L);
  allocate(aie, values * L);
  allocate(bre, values * L);
  allocate(bie, values * L);
  finalize<L><<<int((values + 127) / 128), 128>>>(
      r.N, r.modes, coeff.data, q1.data, q2.data, a.data, b.data, c.data, d.data, ar.data, are.data,
      ai.data, aie.data, br.data, bre.data, bi.data, bie.data);
  download(o.q1r, a.data, values);
  download(o.q1i, b.data, values);
  download(o.q2r, c.data, values);
  download(o.q2i, d.data, values);
  download(o.q1rl, ar.data, values * L);
  download(o.q1re, are.data, values * L);
  download(o.q1il, ai.data, values * L);
  download(o.q1ie, aie.data, values * L);
  download(o.q2rl, br.data, values * L);
  download(o.q2re, bre.data, values * L);
  download(o.q2il, bi.data, values * L);
  download(o.q2ie, bie.data, values * L);
  o.projection_seconds = elapsed(started);
  o.seconds = elapsed(begin);
}
} // namespace accelerated_current
extern "C" __declspec(dllexport) int swe_current_accelerated_v1(const SWECurrentRequest *r,
                                                                SWECurrentOutput *o, char *message,
                                                                int capacity) {
  try {
    if (r->limbs == 1)
      accelerated_current::run<1>(*r, *o);
    else if (r->limbs == 2)
      accelerated_current::run<2>(*r, *o);
    else if (r->limbs == 4)
      accelerated_current::run<4>(*r, *o);
    else
      throw std::runtime_error("Unsupported arithmetic.");
    return 0;
  } catch (const std::exception &e) {
    std::snprintf(message, capacity, "%s", e.what());
    return 1;
  }
}
