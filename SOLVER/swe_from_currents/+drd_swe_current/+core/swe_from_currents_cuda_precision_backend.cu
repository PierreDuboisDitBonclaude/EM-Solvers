#include "swe_from_currents_cuda_expansion.cuh"
#include "swe_ring_nyquist.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

namespace {
using namespace drd_swe_cuda;
__device__ __constant__ const double *current_wire;
__device__ long long wire_sources() { return (long long)current_wire[0]; }
__device__ long long wire_center() { return 7*wire_sources(); }
__device__ long long wire_physics() { return wire_center()+12+3*(long long)current_wire[1]; }
template<int L> __device__ __noinline__ S<L> input_s(long long slot,bool imaginary=false) {
  const int K=(int)current_wire[2]; const long long count=(long long)current_wire[3];
  const double *a=current_wire+5; const int side=imaginary?K:0;
  S<L> result=szero<L>();
  for(int c=0;c<K;++c){
    S<L> term=sfromx(xfrom<L>(a[slot+count*(side+c)]));
    term.e+=(long long)a[slot+count*(side+2*K+c)];
    result=sadd(result,term);
  }
  return result;
}
template<int L> __device__ __noinline__ S<L> sroot(S<L> a) {
  const long long half=a.e/2; const int remainder=int(a.e-2*half);
  for(int c=0;c<L;++c)a.m.v[c]=ldexp(a.m.v[c],remainder);
  S<L> result=sfromx(xsqrt(a.m)); result.e+=half; return result;
}
template<int L> __device__ __noinline__ X<L> sunscale(S<L> a) {
  for(int c=0;c<L;++c)a.m.v[c]=ldexp(a.m.v[c],int(a.e));
  return a.m;
}
template<int L> __device__ __noinline__ X<L> input_x(long long slot) {
  const S<L> value=input_s<L>(slot); X<L> result=value.m;
  for(int c=0;c<L;++c)result.v[c]=ldexp(result.v[c],(int)value.e);
  return result;
}
template<int L> __device__ __noinline__ C<L> input_c(long long slot) {
  C<L> v;v.r=input_s<L>(slot);v.i=input_s<L>(slot,true);return v;
}
template<int L> __device__ __noinline__ C<L> input_j(long long point,int component,bool local) {
  const long long ns=wire_sources(); C<L> result=czero<L>();
  for(int c=0;c<3;++c){
    C<L> j=input_c<L>(3*ns+point+ns*c);
    if(current_wire[4]<0) j.i=sneg(j.i);
    const X<L> rotation=local?xfrom<L>(c==component?1.0:0.0):
        input_x<L>(wire_center()+3+c+3*component);
    result=cadd(result,cmulx(j,rotation));
  }
  return result;
}
template<int L> __device__ __noinline__ S<L> input_xyz(long long point,int component,
                                           long long count,bool target,bool local) {
  const long long start=target?wire_center()+12:0;
  S<L> result=szero<L>();
  for(int c=0;c<3;++c){
    const S<L> relative=ssub(input_s<L>(start+point+count*c),input_s<L>(wire_center()+c));
    const X<L> rotation=local?xfrom<L>(c==component?1.0:0.0):
        input_x<L>(wire_center()+3+c+3*component);
    result=sadd(result,smulx(relative,rotation));
  }
  return result;
}


template <int L>
__device__ void regular_radial(int N, const X<L> &argument, S<L> *j) {
  const int highest = N + 1;
  X<L> sine, cosine;
  xsincos(argument, sine, cosine);
  const X<L> argument_squared = xmul(argument, argument);
  const S<L> exact_j_zero = sfromx(xdiv(sine, argument));
  j[0] = exact_j_zero;
  j[1] = sfromx(xsub(xdiv(sine, argument_squared),
                      xdiv(cosine, argument)));
  if (xvisible(argument) > double(N) + 20.0) {
    for (int n = 1; n < highest; ++n) {
      const X<L> factor = xdiv(xfrom<L>(2 * n + 1), argument);
      j[n + 1] = ssub(smulx(j[n], factor), j[n - 1]);
    }
    return;
  }
  const int limit_a = highest + (53*L+16>96?53*L+16:96);
  const int limit_b = highest + int(1.5 * sqrt(double(N + 1)) + 16.0);
  const int limit = limit_a > limit_b ? limit_a : limit_b;
  S<L> next = szero<L>();
  S<L> current = sfromx(xfrom<L>(1.0));
  for (int n = limit; n >= 1; --n) {
    const X<L> factor = xdiv(xfrom<L>(2 * n + 1), argument);
    const S<L> previous = ssub(smulx(current, factor), next);
    if (n - 1 <= highest) j[n - 1] = previous;
    next = current;
    current = previous;
  }
  const S<L> normalization = sdiv(exact_j_zero, j[0]);
  for (int n = 0; n <= highest; ++n)
    j[n] = smul(j[n], normalization);
}

template <int L>
__device__ void ring_spectrum(long long first, long long last, int m,
    long long point_count, const double *xyz, const double *current_real,
    const double *current_imag, const double *weights, const double *center,
    C<L> &jr_sum, C<L> &jt_sum, C<L> &jp_sum, S<L> &radius,
    X<L> &sine_theta, X<L> &cosine_theta) {
  jr_sum = czero<L>();
  jt_sum = czero<L>();
  jp_sum = czero<L>();
  for (long long point = first; point < last; ++point) {
    const S<L> x = input_xyz<L>(point,0,point_count,false,false);
    const S<L> y = input_xyz<L>(point,1,point_count,false,false);
    const S<L> z = input_xyz<L>(point,2,point_count,false,false);
    const S<L> rho = sroot(sadd(smul(x,x),smul(y,y)));
    const S<L> point_radius = sroot(sadd(smul(rho,rho),smul(z,z)));
    const X<L> st = sunscale(sdiv(rho, point_radius));
    const X<L> ct = sunscale(sdiv(z, point_radius));
    const bool on_axis = xvisible(rho.m) == 0.0;
    const X<L> cp = on_axis ? xfrom<L>(1.0) : sunscale(sdiv(x, rho));
    const X<L> sp = on_axis ? xzero<L>() : sunscale(sdiv(y, rho));
    if (point == first) {
      radius = point_radius;
      sine_theta = st;
      cosine_theta = ct;
    }
    const C<L> jx=input_j<L>(point,0,false);
    const C<L> jy=input_j<L>(point,1,false);
    const C<L> jz=input_j<L>(point,2,false);
    const C<L> jr = cadd(cadd(cmulx(jx, xmul(st, cp)),
        cmulx(jy, xmul(st, sp))), cmulx(jz, ct));
    const C<L> jt = cadd(cadd(cmulx(jx, xmul(ct, cp)),
        cmulx(jy, xmul(ct, sp))), cmulx(jz, xneg(st)));
    const C<L> jp = cadd(cmulx(jx, xneg(sp)), cmulx(jy, cp));
    const C<L> phase = cpow(cfromxy(cp, xneg(sp)), m);
    const S<L> weight = input_s<L>(6*point_count+point);
    jr_sum = cadd(jr_sum, cmuls(cmul(jr, phase), weight));
    jt_sum = cadd(jt_sum, cmuls(cmul(jt, phase), weight));
    jp_sum = cadd(jp_sum, cmuls(cmul(jp, phase), weight));
  }
}

template <int L>
__device__ void accumulate_degree(int n, int m, int absolute_m,
    const X<L> &argument, const X<L> &sine_theta,
    const X<L> &cosine_theta, const S<L> &p, const S<L> &d,
    const S<L> *j, const C<L> &jr, const C<L> &jt, const C<L> &jp,
    C<L> &q1, C<L> &q2) {
  S<L> v = szero<L>();
  if (xvisible(sine_theta) != 0.0)
    v = smulx(p, xdiv(xfrom<L>(m), sine_theta));
  else if (absolute_m == 1) {
    int pole_sign = m;
    if (xvisible(cosine_theta) < 0.0) pole_sign = -pole_sign;
    v = smulx(d, xfrom<L>(pole_sign));
  }
  const S<L> radial = j[n];
  const S<L> radial_two = sdivx(ssub(
      smulx(j[n - 1], xfrom<L>(n + 1)),
      smulx(j[n + 1], xfrom<L>(n))), xfrom<L>(2 * n + 1));
  const S<L> beta = smulx(radial,
      xdiv(xmul(xfrom<L>(n), xfrom<L>(n + 1)), argument));
  const C<L> minus_i = cfromxy(xzero<L>(), xfrom<L>(-1.0));
  const C<L> first_tangent = cadd(cmul(cmuls(jt, v), minus_i),
                                     cneg(cmuls(jp, d)));
  q1 = cadd(q1, cmuls(first_tangent, radial));
  const C<L> radial_current = cmuls(cmuls(jr, p), beta);
  const C<L> second_tangent = cadd(cmuls(jt, d),
                                      cmul(cmuls(jp, v), minus_i));
  q2 = cadd(q2, cadd(radial_current, cmuls(second_tangent, radial_two)));
}

template <int L>
__device__ void add_ring_to_mode(int N, int m, const X<L> &argument,
    const X<L> &sine_theta, const X<L> &cosine_theta, const S<L> *j,
    const C<L> &jr, const C<L> &jt, const C<L> &jp, C<L> *q1, C<L> *q2) {
  const int absolute_m = m < 0 ? -m : m;
  S<L> previous_p = sfromx(xdiv(xfrom<L>(1.0), xsqrt(xfrom<L>(2.0))));
  S<L> previous_d = szero<L>();
  for (int order = 1; order <= absolute_m; ++order) {
    const X<L> factor = xsqrt(xdiv(xfrom<L>(2 * order + 1),
                                     xfrom<L>(2 * order)));
    const S<L> next_p = smulx(previous_p, xmul(factor, sine_theta));
    const S<L> next_d = smulx(sadd(smulx(previous_p, cosine_theta),
                                      smulx(previous_d, sine_theta)), factor);
    previous_p = next_p;
    previous_d = next_d;
  }
  if (absolute_m >= 1)
    accumulate_degree(absolute_m, m, absolute_m, argument, sine_theta,
        cosine_theta, previous_p, previous_d, j, jr, jt, jp,
        q1[absolute_m - 1], q2[absolute_m - 1]);
  if (absolute_m >= N) return;
  const X<L> first_factor = xsqrt(xfrom<L>(2 * absolute_m + 3));
  S<L> current_p = smulx(previous_p, xmul(first_factor, cosine_theta));
  S<L> current_d = smulx(sadd(smulx(previous_p, xneg(sine_theta)),
                                 smulx(previous_d, cosine_theta)),
                            first_factor);
  accumulate_degree(absolute_m + 1, m, absolute_m, argument, sine_theta,
      cosine_theta, current_p, current_d, j, jr, jt, jp,
      q1[absolute_m], q2[absolute_m]);
  for (int n = absolute_m + 2; n <= N; ++n) {
    const X<L> nn = xfrom<L>(n);
    const X<L> mm = xfrom<L>(absolute_m);
    const X<L> nn_squared = xmul(nn, nn);
    const X<L> mm_squared = xmul(mm, mm);
    const X<L> a = xsqrt(xdiv(xsub(xscale(nn_squared, 4.0),
                                      xfrom<L>(1.0)),
                                  xsub(nn_squared, mm_squared)));
    const X<L> nm1 = xfrom<L>(n - 1);
    const X<L> b = xsqrt(xdiv(xmul(xfrom<L>(2 * n + 1),
        xsub(xmul(nm1, nm1), mm_squared)),
        xmul(xfrom<L>(2 * n - 3), xsub(nn_squared, mm_squared))));
    const S<L> next_p = ssub(smulx(current_p, xmul(a, cosine_theta)),
                                smulx(previous_p, b));
    const S<L> next_d = ssub(smulx(sadd(
        smulx(current_p, xneg(sine_theta)),
        smulx(current_d, cosine_theta)), a), smulx(previous_d, b));
    previous_p = current_p;
    previous_d = current_d;
    current_p = next_p;
    current_d = next_d;
    accumulate_degree(n, m, absolute_m, argument, sine_theta,
        cosine_theta, current_p, current_d, j, jr, jt, jp,
        q1[n - 1], q2[n - 1]);
  }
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
__device__ void store_value(const C<L> &value, std::size_t output,
    std::size_t value_count, double *visible_real, double *visible_imag,
    double *real_limb, long long *real_exponent,
    double *imag_limb, long long *imag_exponent) {
  visible_real[output] = svisible(value.r);
  visible_imag[output] = svisible(value.i);
#pragma unroll
  for (int limb = 0; limb < L; ++limb) {
    const std::size_t slot = output + value_count * limb;
    real_limb[slot] = value.r.m.v[limb];
    imag_limb[slot] = value.i.m.v[limb];
    real_exponent[slot] = value.r.e;
    imag_exponent[slot] = value.i.e;
  }
}

template <int L>
__global__ void projection_kernel(int N, long long point_count,
    int ring_count, int mode_count, const double *xyz,
    const double *current_real, const double *current_imag,
    const double *weights, const long long *ring_start, const double *center,
    const double *active_m, double wave_number, double impedance,
    C<L> *q1_workspace, C<L> *q2_workspace, S<L> *radial_workspace,
    double *q1_real, double *q1_imag, double *q2_real, double *q2_imag,
    double *q1_real_limb, long long *q1_real_exponent,
    double *q1_imag_limb, long long *q1_imag_exponent,
    double *q2_real_limb, long long *q2_real_exponent,
    double *q2_imag_limb, long long *q2_imag_exponent) {
  const int mode_index = blockIdx.x * blockDim.x + threadIdx.x;
  if (mode_index >= mode_count) return;
  const int m = int(active_m[mode_index]);
  C<L> *q1 = q1_workspace + std::size_t(mode_index) * N;
  C<L> *q2 = q2_workspace + std::size_t(mode_index) * N;
  S<L> *j = radial_workspace + std::size_t(mode_index) * (N + 2);
  for (int n = 0; n < N; ++n) {
    q1[n] = czero<L>();
    q2[n] = czero<L>();
  }
  const S<L> k = input_s<L>(wire_physics());
  for (int ring = 0; ring < ring_count; ++ring) {
    if (!swe_ring_resolves_mode(m, ring_start[ring + 1] - ring_start[ring])) continue;
    C<L> jr, jt, jp;
    S<L> radius; X<L>  sine_theta, cosine_theta;
    ring_spectrum(ring_start[ring], ring_start[ring + 1], m,
        point_count, xyz, current_real, current_imag, weights, center,
        jr, jt, jp, radius, sine_theta, cosine_theta);
    const X<L> argument = sunscale(smul(k, radius));
    regular_radial(N, argument, j);
    add_ring_to_mode(N, m, argument, sine_theta, cosine_theta, j,
        jr, jt, jp, q1, q2);
  }
  const S<L> common = sneg(smul(k,sroot(input_s<L>(wire_physics()+1))));
  const int first_degree = (m < 0 ? -m : m) > 1 ? (m < 0 ? -m : m) : 1;
  const std::size_t value_count = std::size_t(mode_count) * N;
  for (int n = 1; n <= N; ++n) {
    if (n >= first_degree) {
      const S<L> scale = smulx(common, alpha_value<L>(n, m));
      q1[n - 1] = cmuls(q1[n - 1], scale);
      q2[n - 1] = cmuls(q2[n - 1], scale);
    }
    const std::size_t output = mode_index + std::size_t(mode_count) * (n - 1);
    store_value(q1[n - 1], output, value_count, q1_real, q1_imag,
        q1_real_limb, q1_real_exponent, q1_imag_limb, q1_imag_exponent);
    store_value(q2[n - 1], output, value_count, q2_real, q2_imag,
        q2_real_limb, q2_real_exponent, q2_imag_limb, q2_imag_exponent);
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
int run_precision(int N, long long point_count, int ring_count,
    int mode_count, const double *xyz, const double *current_real,
    const double *current_imag, const double *weights,
    const long long *ring_start, const double *center,
    const double *active_m, double wave_number, double impedance,
    double *q1_real, double *q1_imag, double *q2_real, double *q2_imag,
    double *q1_real_limb, long long *q1_real_exponent,
    double *q1_imag_limb, long long *q1_imag_exponent,
    double *q2_real_limb, long long *q2_real_exponent,
    double *q2_imag_limb, long long *q2_imag_exponent,
    double *timing, char *error, int error_capacity,
    const double *wire, long long wire_count) {
  const std::size_t points = std::size_t(point_count);
  const std::size_t modes = std::size_t(mode_count);
  const std::size_t values = modes * std::size_t(N);
  const std::size_t components = values * L;
  DeviceBuffer<double> d_xyz, d_cr, d_ci, d_weights, d_center, d_m, d_wire;
  DeviceBuffer<long long> d_ring_start;
  DeviceBuffer<C<L>> d_q1_workspace, d_q2_workspace;
  DeviceBuffer<S<L>> d_radial_workspace;
  DeviceBuffer<double> d_q1r, d_q1i, d_q2r, d_q2i;
  DeviceBuffer<double> d_q1rl, d_q1il, d_q2rl, d_q2il;
  DeviceBuffer<long long> d_q1re, d_q1ie, d_q2re, d_q2ie;
  if (!copy_input(d_wire,wire,wire_count) ||
      cudaMemcpyToSymbol(current_wire,&d_wire.data,sizeof(double*))!=cudaSuccess ||
      !copy_input(d_xyz, xyz, points * 3) ||
      !copy_input(d_cr, current_real, points * 3) ||
      !copy_input(d_ci, current_imag, points * 3) ||
      !copy_input(d_weights, weights, points) ||
      !copy_input(d_ring_start, ring_start, std::size_t(ring_count + 1)) ||
      !copy_input(d_center, center, 3) || !copy_input(d_m, active_m, modes) ||
      !d_q1_workspace.allocate(values) || !d_q2_workspace.allocate(values) ||
      !d_radial_workspace.allocate(modes * std::size_t(N + 2)) ||
      !d_q1r.allocate(values) || !d_q1i.allocate(values) ||
      !d_q2r.allocate(values) || !d_q2i.allocate(values) ||
      !d_q1rl.allocate(components) || !d_q1il.allocate(components) ||
      !d_q2rl.allocate(components) || !d_q2il.allocate(components) ||
      !d_q1re.allocate(components) || !d_q1ie.allocate(components) ||
      !d_q2re.allocate(components) || !d_q2ie.allocate(components)) {
    set_error(error, error_capacity, "CUDA allocation or input copy failed.");
    return 2;
  }
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start);
  const int threads = 64;
  const int blocks = (mode_count + threads - 1) / threads;
  projection_kernel<L><<<blocks, threads>>>(N, point_count, ring_count,
      mode_count, d_xyz.data, d_cr.data, d_ci.data, d_weights.data,
      d_ring_start.data, d_center.data, d_m.data, wave_number, impedance,
      d_q1_workspace.data, d_q2_workspace.data, d_radial_workspace.data,
      d_q1r.data, d_q1i.data, d_q2r.data, d_q2i.data,
      d_q1rl.data, d_q1re.data, d_q1il.data, d_q1ie.data,
      d_q2rl.data, d_q2re.data, d_q2il.data, d_q2ie.data);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float milliseconds = 0.0f;
  cudaEventElapsedTime(&milliseconds, start, stop);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  const cudaError_t launch_status = cudaGetLastError();
  if (launch_status != cudaSuccess) {
    set_error(error, error_capacity, cudaGetErrorString(launch_status));
    return 3;
  }
#define COPY_OUT(host, device, count) \
  if (cudaMemcpy(host, device.data, (count) * sizeof(*(host)), \
                 cudaMemcpyDeviceToHost) != cudaSuccess) { \
    set_error(error, error_capacity, "CUDA output copy failed."); return 4; }
  COPY_OUT(q1_real, d_q1r, values);
  COPY_OUT(q1_imag, d_q1i, values);
  COPY_OUT(q2_real, d_q2r, values);
  COPY_OUT(q2_imag, d_q2i, values);
  COPY_OUT(q1_real_limb, d_q1rl, components);
  COPY_OUT(q1_real_exponent, d_q1re, components);
  COPY_OUT(q1_imag_limb, d_q1il, components);
  COPY_OUT(q1_imag_exponent, d_q1ie, components);
  COPY_OUT(q2_real_limb, d_q2rl, components);
  COPY_OUT(q2_real_exponent, d_q2re, components);
  COPY_OUT(q2_imag_limb, d_q2il, components);
  COPY_OUT(q2_imag_exponent, d_q2ie, components);
#undef COPY_OUT
  timing[0] = double(milliseconds) * 1e-3;
  timing[1] = double(point_count);
  timing[2] = double(mode_count);
  return 0;
}
}  // namespace

#ifdef _WIN32
#define DRD_EXPORT extern "C" __declspec(dllexport)
#else
#define DRD_EXPORT extern "C"
#endif

DRD_EXPORT int swe_from_currents_cuda_transport_run(int precision, int N,
    long long point_count, int ring_count, int mode_count,
    const double *xyz, const double *current_real, const double *current_imag,
    const double *weights, const long long *ring_start, const double *center,
    const double *active_m, double wave_number, double impedance,
    double *q1_real, double *q1_imag, double *q2_real, double *q2_imag,
    double *q1_real_limb, long long *q1_real_exponent,
    double *q1_imag_limb, long long *q1_imag_exponent,
    double *q2_real_limb, long long *q2_real_exponent,
    double *q2_imag_limb, long long *q2_imag_exponent,
    double *timing, char *error, int error_capacity,
    const double *wire, long long wire_count) {
  if (N < 1 || point_count < 1 || ring_count < 1 || mode_count < 1 ||
      wave_number <= 0.0 || impedance <= 0.0) {
    set_error(error, error_capacity, "Invalid SWE projection input.");
    return 1;
  }
  if (precision == 1)
    return run_precision<1>(N, point_count, ring_count, mode_count, xyz,
        current_real, current_imag, weights, ring_start, center, active_m,
        wave_number, impedance, q1_real, q1_imag, q2_real, q2_imag,
        q1_real_limb, q1_real_exponent, q1_imag_limb, q1_imag_exponent,
        q2_real_limb, q2_real_exponent, q2_imag_limb, q2_imag_exponent,
        timing, error, error_capacity, wire, wire_count);
  if (precision == 2)
    return run_precision<2>(N, point_count, ring_count, mode_count, xyz,
        current_real, current_imag, weights, ring_start, center, active_m,
        wave_number, impedance, q1_real, q1_imag, q2_real, q2_imag,
        q1_real_limb, q1_real_exponent, q1_imag_limb, q1_imag_exponent,
        q2_real_limb, q2_real_exponent, q2_imag_limb, q2_imag_exponent,
        timing, error, error_capacity, wire, wire_count);
  if (precision == 4)
    return run_precision<4>(N, point_count, ring_count, mode_count, xyz,
        current_real, current_imag, weights, ring_start, center, active_m,
        wave_number, impedance, q1_real, q1_imag, q2_real, q2_imag,
        q1_real_limb, q1_real_exponent, q1_imag_limb, q1_imag_exponent,
        q2_real_limb, q2_real_exponent, q2_imag_limb, q2_imag_exponent,
        timing, error, error_capacity, wire, wire_count);
  set_error(error, error_capacity, "Unknown SWE projection precision.");
  return 5;
}
