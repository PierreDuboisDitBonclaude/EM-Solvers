#include "imported_swe_cuda_expansion.cuh"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>

#ifdef _WIN32
#define DRD_EXPORT extern "C" __declspec(dllexport)
#else
#define DRD_EXPORT extern "C"
#endif

namespace {
using namespace drd_swe_cuda;

template <int L> __device__ __forceinline__ C<L> cfrom(double real_value,
                                                        double imag_value) {
  return cfromxy(xfrom<L>(real_value), xfrom<L>(imag_value));
}

template <int L> __device__ __forceinline__ C<L> cconj(C<L> value) {
  value.i = sneg(value.i);
  return value;
}

template <int L> __device__ __forceinline__ C<L> cdiv(const C<L> &a,
                                                       const C<L> &b) {
  const S<L> denominator = sadd(smul(b.r, b.r), smul(b.i, b.i));
  const C<L> numerator = cmul(a, cconj(b));
  return {sdiv(numerator.r, denominator), sdiv(numerator.i, denominator)};
}

template <int L> __device__ __forceinline__ X<L> alpha_value(int n, int m) {
  X<L> denominator = xsqrt(xmul(xscale(xpi<L>(), 2.0),
                                xfrom<L>(double(n * (n + 1)))));
  X<L> value = xdiv(xfrom<L>(1.0), denominator);
  if (m > 0 && (m & 1)) value = xneg(value);
  return value;
}

template <int L>
__device__ __noinline__ S<L> boundary_value(const double *data,int row,int rows) {
  S<L> value=szero<L>();
  for(int l=0;l<L;++l)
    value=sadd(value,snormalize(xfrom<L>(data[row+rows*l]),
        static_cast<long long>(data[row+rows*(L+l)])));
  return value;
}

template <int L>
__device__ __noinline__ X<L> sunscale(const S<L> &value,int *invalid) {
  if(siszero(value)) return xzero<L>();
  if(value.e>1024 || value.e < -1074) {
    atomicExch(invalid,1); return xfrom<L>(1.0);
  }
  const X<L> result=xscale2(value.m,value.e);
  const X<L> restored=xscale2(result,-value.e);
  for(int l=0;l<L;++l) {
    if(!isfinite(result.v[l]) || restored.v[l]!=value.m.v[l]) {
      atomicExch(invalid,1); return xfrom<L>(1.0);
    }
  }
  return result;
}

template <int L> __device__ S<L> ssqrt(const S<L> &value) {
  const long long half=value.e/2;
  return snormalize(xsqrt(xscale2(value.m,value.e-2*half)),half);
}

template <int L> struct PhysicalInput { S<L> k,eta,radius,reference; };

template <int L>
__device__ __noinline__ PhysicalInput<L> physical_core(const double *data,int rows,int *invalid) {
  const S<L> f=boundary_value<L>(data,0,rows),one=sfromx(xfrom<L>(1.0));
  const S<L> two_pi=sfromx(xscale(xpi<L>(),2.0));
  PhysicalInput<L> p;
  for(int row=0;row<9;++row)
    if(!(xvisible(boundary_value<L>(data,row,rows).m)>0)) atomicExch(invalid,1);
  if(data[13]==1)
    p.k=smul(boundary_value<L>(data,4,rows),sdiv(f,boundary_value<L>(data,15,rows)));
  else if(data[13]==2)
    p.k=smul(sdiv(two_pi,boundary_value<L>(data,7,rows)),sdiv(f,boundary_value<L>(data,15,rows)));
  else p.k=smul(two_pi,sdiv(f,boundary_value<L>(data,1,rows)));
  if(data[14]==1) p.eta=boundary_value<L>(data,5,rows);
  else if(data[14]==2) p.eta=sdiv(one,boundary_value<L>(data,6,rows));
  else p.eta=ssqrt(sdiv(boundary_value<L>(data,2,rows),boundary_value<L>(data,3,rows)));
  p.radius=boundary_value<L>(data,8,rows);p.reference=boundary_value<L>(data,9,rows);
  if(!(xvisible(p.k.m)>0) || !(xvisible(p.eta.m)>0) || !(xvisible(p.radius.m)>0)) {
    atomicExch(invalid,1);p.k=one;p.eta=one;p.radius=one;
  }
  return p;
}

template <int L>
__device__ __forceinline__ C<L> field_sample(const double *re, const double *im,
                                             size_t sample, size_t count) {
  S<L> r=szero<L>(), i=szero<L>();
  for(int limb=0;limb<L;++limb) {
    r=sadd(r,snormalize(xfrom<L>(re[sample+count*limb]),static_cast<long long>(re[sample+count*(L+limb)])));
    i=sadd(i,snormalize(xfrom<L>(im[sample+count*limb]),static_cast<long long>(im[sample+count*(L+limb)])));
  }
  return {r,i};
}

template <int L>
__device__ void regular_radial(int N, const X<L> &argument, S<L> *j,
                               S<L> *work, int work_count) {
  const int highest = N + 1;
  X<L> sine_value, cosine_value;
  xsincos(argument, sine_value, cosine_value);
  const X<L> argument_squared = xmul(argument, argument);
  j[0] = sfromx(xdiv(sine_value, argument));
  j[1] = sfromx(xsub(xdiv(sine_value, argument_squared),
                     xdiv(cosine_value, argument)));
  if (xvisible(argument) > double(N) + 20.0) {
    for (int n = 1; n < highest; ++n) {
      const X<L> factor = xdiv(xfrom<L>(double(2 * n + 1)), argument);
      j[n + 1] = ssub(smulx(j[n], factor), j[n - 1]);
    }
    return;
  }
  for (int index = 0; index < work_count; ++index) work[index] = szero<L>();
  const int limit = work_count - 2;
  work[limit] = sfromx(xfrom<L>(1.0));
  for (int n = limit; n >= 1; --n) {
    const X<L> factor = xdiv(xfrom<L>(double(2 * n + 1)), argument);
    work[n - 1] = ssub(smulx(work[n], factor), work[n + 1]);
  }
  const S<L> normalization = sdiv(j[0], work[0]);
  for (int n = 0; n <= highest; ++n) j[n] = smul(work[n], normalization);
}

template <int L>
__global__ void radial_kernel(int N, bool farfield, double radius,
                              double wave_number, const double *boundary, int boundary_rows, int *invalid, C<L> *radial,
                              C<L> *radial_two, S<L> *j, S<L> *y,
                              S<L> *work, int work_count) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  if (farfield) {
    const X<L> scale = xsqrt(xscale(xpi<L>(), 4.0));
    const C<L> minus_i = cfrom<L>(0.0, -1.0);
    for (int n = 1; n <= N; ++n) {
      radial[n - 1] = cmulx(cpow(minus_i, n + 1), scale);
      radial_two[n - 1] = cmulx(cpow(minus_i, n), scale);
    }
    return;
  }
  const auto physical=physical_core<L>(boundary,boundary_rows,invalid);
  const X<L> argument=sunscale(smul(physical.k,physical.radius),invalid);
  regular_radial(N, argument, j, work, work_count);
  X<L> sine_value, cosine_value;
  xsincos(argument, sine_value, cosine_value);
  const X<L> argument_squared = xmul(argument, argument);
  y[0] = sfromx(xneg(xdiv(cosine_value, argument)));
  y[1] = sfromx(xsub(xneg(xdiv(cosine_value, argument_squared)),
                     xdiv(sine_value, argument)));
  for (int n = 1; n < N + 1; ++n) {
    const X<L> factor = xdiv(xfrom<L>(double(2 * n + 1)), argument);
    y[n + 1] = ssub(smulx(y[n], factor), y[n - 1]);
  }
  for (int n = 1; n <= N; ++n) {
    const S<L> j_two = sdivx(
        ssub(smulx(j[n - 1], xfrom<L>(double(n + 1))),
             smulx(j[n + 1], xfrom<L>(double(n)))),
        xfrom<L>(double(2 * n + 1)));
    const S<L> y_two = sdivx(
        ssub(smulx(y[n - 1], xfrom<L>(double(n + 1))),
             smulx(y[n + 1], xfrom<L>(double(n)))),
        xfrom<L>(double(2 * n + 1)));
    radial[n - 1] = {j[n], y[n]};
    radial_two[n - 1] = {j_two, y_two};
  }
}

#include "imported_swe_sampling_cuda_core.cuh"

template <int L>
__device__ __forceinline__ void accumulate_degree(
    int N, int mode_index, int mode_count, int n, int analysis_m,
    const X<L> &sine_theta, bool pole, bool south, const S<L> &p,
    const S<L> &d, const C<L> &cr, const C<L> &ct, const C<L> &cp,
    const C<L> *radial, const C<L> *radial_two, const X<L> &argument,
    bool farfield, C<L> *sum_one, C<L> *sum_two) {
  if (n < 1 || n > N) return;
  S<L> v = szero<L>();
  if (pole) {
    if (abs(analysis_m) == 1) {
      int factor = south ? -analysis_m : analysis_m;
      v = smulx(d, xfrom<L>(double(factor)));
    }
  } else {
    v = smulx(p, xdiv(xfrom<L>(double(analysis_m)), sine_theta));
  }
  const C<L> radial_projection = cmuls(cr, p);
  const C<L> d_phi_projection = cmuls(cp, d);
  const C<L> m_theta_projection = cmuls(ct, v);
  const C<L> d_theta_projection = cmuls(ct, d);
  const C<L> m_phi_projection = cmuls(cp, v);
  const X<L> alpha = alpha_value<L>(n, analysis_m);
  const C<L> imaginary_unit = cfrom<L>(0.0, 1.0);
  const C<L> first_projection =
      cadd(cmul(m_theta_projection, imaginary_unit), cneg(d_phi_projection));
  const size_t slot = static_cast<size_t>(mode_index) +
                      static_cast<size_t>(mode_count) * (n - 1);
  sum_one[slot] = cadd(sum_one[slot],
      cmul(cmulx(radial[n - 1], alpha), first_projection));
  const C<L> second_projection =
      cadd(d_theta_projection, cmul(m_phi_projection, imaginary_unit));
  C<L> increment =
      cmul(cmulx(radial_two[n - 1], alpha), second_projection);
  if (!farfield) {
    const X<L> beta =
        xdiv(xfrom<L>(double(n * (n + 1))), argument);
    increment = cadd(increment,
        cmul(cmulx(radial[n - 1], xmul(alpha, beta)), radial_projection));
  }
  sum_two[slot] = cadd(sum_two[slot], increment);
}

template <int L>
__device__ __forceinline__ void store_scaled(
    const S<L> &value, size_t value_index, size_t value_count,
    double *limbs, long long *exponents) {
#pragma unroll
  for (int limb = 0; limb < L; ++limb) {
    const size_t output = value_index + value_count * limb;
    limbs[output] = value.m.v[limb];
    exponents[output] = value.e;
  }
}

template <int L>
__global__ void export_physical_core(const double *boundary,int rows,int *invalid,
    double *mantissa,long long *exponent) {
  if(threadIdx.x || blockIdx.x) return;
  const auto p=physical_core<L>(boundary,rows,invalid);
  for(int row=0;row<8;++row) {
    S<L> value=boundary_value<L>(boundary,row,rows);
    if(row==4) value=p.k;
    else if(row==5) value=p.eta;
    else if(row==6) value=sdiv(sfromx(xfrom<L>(1.0)),p.eta);
    else if(row==7) value=sdiv(sfromx(xscale(xpi<L>(),2.0)),p.k);
    store_scaled(value,row,8,mantissa,exponent);
  }
}

template <int L>
__global__ void analysis_kernel(
    int N, int theta_count, int phi_count, int maximum_m, bool farfield,
    const double *theta, const double *weights, const double *phi,
    const double *er_real, const double *er_imag, const double *et_real,
    const double *et_imag, const double *ep_real, const double *ep_imag,
    double radius, double wave_number, double admittance,
    const double *boundary,int *invalid,const X<L> *sampling, const C<L> *field, const C<L> *radial, const C<L> *radial_two, C<L> *sum_one,
    C<L> *sum_two, double *q_real, double *q_imag, double *q1_real_limb,
    long long *q1_real_exponent, double *q1_imag_limb,
    long long *q1_imag_exponent, double *q2_real_limb,
    long long *q2_real_exponent, double *q2_imag_limb,
    long long *q2_imag_exponent) {
  const int mode_index = blockIdx.x * blockDim.x + threadIdx.x;
  const int mode_count = 2 * maximum_m + 1;
  if (mode_index >= mode_count) return;
  const int output_m = mode_index - maximum_m;
  const int analysis_m = -output_m;
  const int absolute_m = abs(analysis_m);
  for (int n = 1; n <= N; ++n) {
    const size_t slot = static_cast<size_t>(mode_index) +
                        static_cast<size_t>(mode_count) * (n - 1);
    sum_one[slot] = czero<L>();
    sum_two[slot] = czero<L>();
  }
  const double *metadata = er_real + static_cast<size_t>(theta_count)*phi_count*(2*L);
  const auto physical=physical_core<L>(boundary,16+theta_count+phi_count,invalid);
  const X<L> argument=farfield ? xfrom<L>(1.0) : sunscale(smul(physical.k,physical.radius),invalid);

  for (int theta_index = 0; theta_index < theta_count; ++theta_index) {
    C<L> cr, ct, cp;
    spectrum_components<L>(analysis_m,theta_index,theta_count,phi_count,sampling,field,cr,ct,cp);
    const X<L> sine_theta=sampling[theta_index],cosine_theta=sampling[theta_count+theta_index];
    const bool pole=xvisible(sine_theta)==0.0;
    const bool north=pole && xvisible(cosine_theta)>0;
    const bool south=pole && !north;
    S<L> previous_p = sfromx(xdiv(xfrom<L>(1.0), xsqrt(xfrom<L>(2.0))));
    S<L> previous_d = szero<L>();
    for (int order = 1; order <= absolute_m; ++order) {
      const X<L> factor = xsqrt(xdiv(xfrom<L>(double(2 * order + 1)),
                                      xfrom<L>(double(2 * order))));
      const S<L> next_p = smulx(previous_p, xmul(factor, sine_theta));
      const S<L> next_d = smulx(
          sadd(smulx(previous_p, cosine_theta),
               smulx(previous_d, sine_theta)), factor);
      previous_p = next_p;
      previous_d = next_d;
    }
    if (absolute_m >= 1)
      accumulate_degree<L>(N, mode_index, mode_count, absolute_m,
          analysis_m, sine_theta, pole, south, previous_p, previous_d,
          cr, ct, cp, radial, radial_two, argument, farfield,
          sum_one, sum_two);
    if (absolute_m >= N) continue;
    const X<L> first_factor = xsqrt(xfrom<L>(double(2 * absolute_m + 3)));
    S<L> current_p = smulx(previous_p, xmul(first_factor, cosine_theta));
    S<L> current_d = smulx(
        sadd(smulx(previous_p, xneg(sine_theta)),
             smulx(previous_d, cosine_theta)), first_factor);
    accumulate_degree<L>(N, mode_index, mode_count, absolute_m + 1,
        analysis_m, sine_theta, pole, south, current_p, current_d,
        cr, ct, cp, radial, radial_two, argument, farfield,
        sum_one, sum_two);
    for (int n = absolute_m + 2; n <= N; ++n) {
      const X<L> nn = xfrom<L>(double(n));
      const X<L> mm = xfrom<L>(double(absolute_m));
      const X<L> nn_squared = xmul(nn, nn);
      const X<L> mm_squared = xmul(mm, mm);
      const X<L> a = xsqrt(xdiv(
          xsub(xscale(nn_squared, 4.0), xfrom<L>(1.0)),
          xsub(nn_squared, mm_squared)));
      const X<L> nm1 = xfrom<L>(double(n - 1));
      const X<L> b = xsqrt(xdiv(
          xmul(xfrom<L>(double(2 * n + 1)),
               xsub(xmul(nm1, nm1), mm_squared)),
          xmul(xfrom<L>(double(2 * n - 3)),
               xsub(nn_squared, mm_squared))));
      const S<L> next_p = ssub(smulx(current_p, xmul(a, cosine_theta)),
                                smulx(previous_p, b));
      const S<L> next_d = ssub(smulx(
          sadd(smulx(current_p, xneg(sine_theta)),
               smulx(current_d, cosine_theta)), a),
          smulx(previous_d, b));
      previous_p = current_p;
      previous_d = current_d;
      current_p = next_p;
      current_d = next_d;
      accumulate_degree<L>(N, mode_index, mode_count, n, analysis_m,
          sine_theta, pole, south, current_p, current_d, cr, ct, cp,
          radial, radial_two, argument, farfield, sum_one, sum_two);
    }
  }

  S<L> integration = sdiv(ssqrt(physical.eta),physical.k);
  C<L> input_factor = cfrom<L>(1.0,0.0);
  if (metadata[0] != 0.0) input_factor = {szero<L>(),sdiv(sfromx(xfrom<L>(1.0)),physical.eta)};
  if (!siszero(physical.reference)) {
    const X<L> kr = sunscale(smul(physical.k,physical.reference),invalid);
    X<L> sn, cs; xsincos(kr,sn,cs);
    input_factor = cmul(input_factor,cmulx(cfromxy(cs,xneg(sn)),xmul(xsqrt(xscale(xpi<L>(),4.0)),kr)));
  }
  if (abs(output_m) & 1) integration = sneg(integration);
  const int full_modes = 2 * N + 1;
  const size_t precision_count = static_cast<size_t>(mode_count) * N;
  for (int n = max(1, abs(output_m)); n <= N; ++n) {
    const size_t slot = static_cast<size_t>(mode_index) +
                        static_cast<size_t>(mode_count) * (n - 1);
    const C<L> denominator_one = cmul(radial[n - 1], radial[n - 1]);
    C<L> denominator_two = cmul(radial_two[n - 1], radial_two[n - 1]);
    if (!farfield) {
      const X<L> correction = xdiv(xfrom<L>(double(n * (n + 1))),
                                    xmul(argument, argument));
      denominator_two = cadd(denominator_two,
                              cmulx(denominator_one, correction));
    }
    const C<L> q1 = cmul(cdiv(cmuls(sum_one[slot], integration), denominator_one),input_factor);
    const C<L> q2 = cmul(cdiv(cmuls(sum_two[slot], integration), denominator_two),input_factor);
    const int row = output_m + N;
    const size_t q1_index = 2 * (static_cast<size_t>(row) +
                            static_cast<size_t>(full_modes) * (n - 1));
    const size_t q2_index = q1_index + 1;
    q_real[q1_index] = svisible(q1.r); q_imag[q1_index] = svisible(q1.i);
    q_real[q2_index] = svisible(q2.r); q_imag[q2_index] = svisible(q2.i);
    store_scaled(q1.r, slot, precision_count,
                 q1_real_limb, q1_real_exponent);
    store_scaled(q1.i, slot, precision_count,
                 q1_imag_limb, q1_imag_exponent);
    store_scaled(q2.r, slot, precision_count,
                 q2_real_limb, q2_real_exponent);
    store_scaled(q2.i, slot, precision_count,
                 q2_imag_limb, q2_imag_exponent);
  }
}

int set_error(char *message, int length, const char *operation,
              cudaError_t status) {
  std::snprintf(message, length, "%s failed: %s", operation,
                cudaGetErrorString(status));
  return static_cast<int>(status) + 1;
}

template <int L>
int run_precision(int N, int theta_count, int phi_count, int maximum_m,
    bool farfield, const double *theta, const double *weights,
    const double *phi, const double *er_real, const double *er_imag,
    const double *et_real, const double *et_imag, const double *ep_real,
    const double *ep_imag, double radius, double wave_number,
    double admittance, const double *boundary, double *q_real, double *q_imag,
    double *q1_real_limb, long long *q1_real_exponent,
    double *q1_imag_limb, long long *q1_imag_exponent,
    double *q2_real_limb, long long *q2_real_exponent,
    double *q2_imag_limb, long long *q2_imag_exponent,
    double *timing, double *physical_limbs,long long *physical_exponents,
    char *error_message, int error_length) {
  const int mode_count = 2 * maximum_m + 1;
  const int full_modes = 2 * N + 1;
  const size_t sample_count = static_cast<size_t>(theta_count) * phi_count;
  const size_t q_count = static_cast<size_t>(2) * full_modes * N;
  const size_t precision_count = static_cast<size_t>(mode_count) * N * L;
  const size_t sum_count = static_cast<size_t>(mode_count) * N;
  const int work_count = N + 3 + (53 * L + 16 > 96 ? 53 * L + 16 : 96);
  const size_t boundary_count=static_cast<size_t>(16+theta_count+phi_count)*2*L;
  double *d_boundary=nullptr,*d_physical_limbs=nullptr;
  long long *d_physical_exponents=nullptr;
  int *d_invalid=nullptr, boundary_status=0;
  double *d_theta = nullptr, *d_weights = nullptr, *d_phi = nullptr;
  double *d_er_real = nullptr, *d_er_imag = nullptr;
  double *d_et_real = nullptr, *d_et_imag = nullptr;
  double *d_ep_real = nullptr, *d_ep_imag = nullptr;
  double *d_q_real = nullptr, *d_q_imag = nullptr;
  double *d_q1rl = nullptr, *d_q1il = nullptr, *d_q2rl = nullptr,
         *d_q2il = nullptr;
  long long *d_q1re = nullptr, *d_q1ie = nullptr, *d_q2re = nullptr,
            *d_q2ie = nullptr;
  X<L> *d_sampling = nullptr;
  C<L> *d_field = nullptr;
  C<L> *d_radial = nullptr, *d_radial_two = nullptr;
  C<L> *d_sum_one = nullptr, *d_sum_two = nullptr;
  S<L> *d_j = nullptr, *d_y = nullptr, *d_work = nullptr;
  cudaEvent_t start = nullptr, stop = nullptr;
  cudaError_t status = cudaSuccess;
#define TRY_CUDA(call) do { status = (call); if (status != cudaSuccess) goto cleanup; } while (0)
#define ALLOCATE(pointer, count) TRY_CUDA(cudaMalloc(&(pointer), (count) * sizeof(*(pointer))))
#define COPY_IN(pointer, source, count) TRY_CUDA(cudaMemcpy((pointer), (source), (count) * sizeof(*(pointer)), cudaMemcpyHostToDevice))
  ALLOCATE(d_physical_limbs,8*L); ALLOCATE(d_physical_exponents,8*L);
  ALLOCATE(d_boundary,boundary_count); ALLOCATE(d_invalid,1);
  TRY_CUDA(cudaMemset(d_invalid,0,sizeof(int)));
  COPY_IN(d_boundary,boundary,boundary_count);
  ALLOCATE(d_sampling,3*theta_count+2*phi_count); ALLOCATE(d_field,3*sample_count);
  ALLOCATE(d_theta, theta_count); ALLOCATE(d_weights, theta_count);
  ALLOCATE(d_phi, phi_count);
  ALLOCATE(d_er_real, sample_count*(2*L+2)); ALLOCATE(d_er_imag, sample_count*(2*L+2));
  ALLOCATE(d_et_real, sample_count*(2*L+2)); ALLOCATE(d_et_imag, sample_count*(2*L+2));
  ALLOCATE(d_ep_real, sample_count*(2*L+2)); ALLOCATE(d_ep_imag, sample_count*(2*L+2));
  ALLOCATE(d_q_real, q_count); ALLOCATE(d_q_imag, q_count);
  ALLOCATE(d_q1rl, precision_count); ALLOCATE(d_q1re, precision_count);
  ALLOCATE(d_q1il, precision_count); ALLOCATE(d_q1ie, precision_count);
  ALLOCATE(d_q2rl, precision_count); ALLOCATE(d_q2re, precision_count);
  ALLOCATE(d_q2il, precision_count); ALLOCATE(d_q2ie, precision_count);
  ALLOCATE(d_radial, N); ALLOCATE(d_radial_two, N);
  ALLOCATE(d_sum_one, sum_count); ALLOCATE(d_sum_two, sum_count);
  ALLOCATE(d_j, N + 2); ALLOCATE(d_y, N + 2); ALLOCATE(d_work, work_count);
  COPY_IN(d_theta, theta, theta_count); COPY_IN(d_weights, weights, theta_count);
  COPY_IN(d_phi, phi, phi_count);
  COPY_IN(d_er_real, er_real, sample_count*(2*L+2)); COPY_IN(d_er_imag, er_imag, sample_count*(2*L+2));
  COPY_IN(d_et_real, et_real, sample_count*(2*L+2)); COPY_IN(d_et_imag, et_imag, sample_count*(2*L+2));
  COPY_IN(d_ep_real, ep_real, sample_count*(2*L+2)); COPY_IN(d_ep_imag, ep_imag, sample_count*(2*L+2));
  TRY_CUDA(cudaMemset(d_q_real, 0, q_count * sizeof(double)));
  TRY_CUDA(cudaMemset(d_q_imag, 0, q_count * sizeof(double)));
  TRY_CUDA(cudaMemset(d_q1rl, 0, precision_count * sizeof(double)));
  TRY_CUDA(cudaMemset(d_q1il, 0, precision_count * sizeof(double)));
  TRY_CUDA(cudaMemset(d_q2rl, 0, precision_count * sizeof(double)));
  TRY_CUDA(cudaMemset(d_q2il, 0, precision_count * sizeof(double)));
  TRY_CUDA(cudaMemset(d_q1re, 0, precision_count * sizeof(long long)));
  TRY_CUDA(cudaMemset(d_q1ie, 0, precision_count * sizeof(long long)));
  TRY_CUDA(cudaMemset(d_q2re, 0, precision_count * sizeof(long long)));
  TRY_CUDA(cudaMemset(d_q2ie, 0, precision_count * sizeof(long long)));
  TRY_CUDA(cudaEventCreate(&start)); TRY_CUDA(cudaEventCreate(&stop));
  TRY_CUDA(cudaEventRecord(start));
  export_physical_core<L><<<1,1>>>(d_boundary,16+theta_count+phi_count,d_invalid,d_physical_limbs,d_physical_exponents);
  azimuth_kernel<L><<<(phi_count+31)/32,32>>>(theta_count,phi_count,d_phi,d_er_imag+sample_count*(2*L),d_boundary,d_invalid,d_sampling);
  sampling_core<L><<<(theta_count+31)/32,32>>>(theta_count,phi_count,d_theta,d_weights,
      d_er_imag+sample_count*(2*L),d_er_real,d_er_imag,d_et_real,d_et_imag,
      d_ep_real,d_ep_imag,d_boundary,d_invalid,d_sampling,d_field);
  radial_kernel<L><<<1, 1>>>(N, farfield, radius, wave_number, d_boundary,16+theta_count+phi_count,d_invalid,d_radial,
      d_radial_two, d_j, d_y, d_work, work_count);
  analysis_kernel<L><<<(mode_count + 31) / 32, 32>>>(N, theta_count,
      phi_count, maximum_m, farfield, d_theta, d_weights, d_phi,
      d_er_real, d_er_imag, d_et_real, d_et_imag, d_ep_real, d_ep_imag,
      radius, wave_number, admittance, d_boundary,d_invalid,d_sampling, d_field, d_radial, d_radial_two,
      d_sum_one, d_sum_two, d_q_real, d_q_imag, d_q1rl, d_q1re,
      d_q1il, d_q1ie, d_q2rl, d_q2re, d_q2il, d_q2ie);
  TRY_CUDA(cudaEventRecord(stop)); TRY_CUDA(cudaEventSynchronize(stop));
  { float milliseconds = 0.0f;
    TRY_CUDA(cudaEventElapsedTime(&milliseconds, start, stop));
    timing[0] = 1e-3 * milliseconds; }
  TRY_CUDA(cudaMemcpy(&boundary_status,d_invalid,sizeof(int),cudaMemcpyDeviceToHost));
  if(boundary_status) goto cleanup;
  TRY_CUDA(cudaMemcpy(physical_limbs,d_physical_limbs,8*L*sizeof(double),cudaMemcpyDeviceToHost));
  TRY_CUDA(cudaMemcpy(physical_exponents,d_physical_exponents,8*L*sizeof(long long),cudaMemcpyDeviceToHost));
  TRY_CUDA(cudaMemcpy(q_real, d_q_real, q_count * sizeof(double), cudaMemcpyDeviceToHost));
  TRY_CUDA(cudaMemcpy(q_imag, d_q_imag, q_count * sizeof(double), cudaMemcpyDeviceToHost));
  TRY_CUDA(cudaMemcpy(q1_real_limb, d_q1rl, precision_count * sizeof(double), cudaMemcpyDeviceToHost));
  TRY_CUDA(cudaMemcpy(q1_real_exponent, d_q1re, precision_count * sizeof(long long), cudaMemcpyDeviceToHost));
  TRY_CUDA(cudaMemcpy(q1_imag_limb, d_q1il, precision_count * sizeof(double), cudaMemcpyDeviceToHost));
  TRY_CUDA(cudaMemcpy(q1_imag_exponent, d_q1ie, precision_count * sizeof(long long), cudaMemcpyDeviceToHost));
  TRY_CUDA(cudaMemcpy(q2_real_limb, d_q2rl, precision_count * sizeof(double), cudaMemcpyDeviceToHost));
  TRY_CUDA(cudaMemcpy(q2_real_exponent, d_q2re, precision_count * sizeof(long long), cudaMemcpyDeviceToHost));
  TRY_CUDA(cudaMemcpy(q2_imag_limb, d_q2il, precision_count * sizeof(double), cudaMemcpyDeviceToHost));
  TRY_CUDA(cudaMemcpy(q2_imag_exponent, d_q2ie, precision_count * sizeof(long long), cudaMemcpyDeviceToHost));
cleanup:
  if (start) cudaEventDestroy(start); if (stop) cudaEventDestroy(stop);
  cudaFree(d_physical_limbs); cudaFree(d_physical_exponents);
  cudaFree(d_boundary); cudaFree(d_invalid);
  cudaFree(d_sampling); cudaFree(d_field);
  cudaFree(d_theta); cudaFree(d_weights); cudaFree(d_phi);
  cudaFree(d_er_real); cudaFree(d_er_imag); cudaFree(d_et_real);
  cudaFree(d_et_imag); cudaFree(d_ep_real); cudaFree(d_ep_imag);
  cudaFree(d_q_real); cudaFree(d_q_imag); cudaFree(d_q1rl); cudaFree(d_q1re);
  cudaFree(d_q1il); cudaFree(d_q1ie); cudaFree(d_q2rl); cudaFree(d_q2re);
  cudaFree(d_q2il); cudaFree(d_q2ie); cudaFree(d_radial);
  cudaFree(d_radial_two); cudaFree(d_sum_one); cudaFree(d_sum_two);
  cudaFree(d_j); cudaFree(d_y); cudaFree(d_work);
  if (status != cudaSuccess)
    return set_error(error_message, error_length, "CUDA sphere analysis", status);
  if(boundary_status) {
    std::snprintf(error_message,error_length,"Physical input is nonpositive or exceeds selected dimensionless arithmetic range.");
    return -3;
  }
  error_message[0] = '\0';
  return 0;
#undef TRY_CUDA
#undef ALLOCATE
#undef COPY_IN
}
}  // namespace

DRD_EXPORT int imported_swe_cuda_precision_transport_v4(
    int precision, int N, int theta_count, int phi_count, int maximum_m,
    int farfield, const double *theta, const double *weights,
    const double *phi, const double *er_real, const double *er_imag,
    const double *et_real, const double *et_imag, const double *ep_real,
    const double *ep_imag, double radius, double wave_number,
    double admittance, const double *boundary, double *q_real, double *q_imag,
    double *q1_real_limb, long long *q1_real_exponent,
    double *q1_imag_limb, long long *q1_imag_exponent,
    double *q2_real_limb, long long *q2_real_exponent,
    double *q2_imag_limb, long long *q2_imag_exponent,
    double *timing, double *physical_limbs,long long *physical_exponents,
    char *error_message, int error_length) {
  if (N < 1 || theta_count < 2 || phi_count < 1 || maximum_m < 0 ||
      maximum_m > N || boundary == nullptr) {
    std::snprintf(error_message, error_length, "Invalid sphere-analysis input.");
    return -1;
  }
  if (precision == 1)
    return run_precision<1>(N, theta_count, phi_count, maximum_m,
        farfield != 0, theta, weights, phi, er_real, er_imag, et_real,
        et_imag, ep_real, ep_imag, radius, wave_number, admittance, boundary,
        q_real, q_imag, q1_real_limb, q1_real_exponent, q1_imag_limb,
        q1_imag_exponent, q2_real_limb, q2_real_exponent, q2_imag_limb,
        q2_imag_exponent, timing, physical_limbs,physical_exponents,error_message, error_length);
  if (precision == 2)
    return run_precision<2>(N, theta_count, phi_count, maximum_m,
        farfield != 0, theta, weights, phi, er_real, er_imag, et_real,
        et_imag, ep_real, ep_imag, radius, wave_number, admittance, boundary,
        q_real, q_imag, q1_real_limb, q1_real_exponent, q1_imag_limb,
        q1_imag_exponent, q2_real_limb, q2_real_exponent, q2_imag_limb,
        q2_imag_exponent, timing, physical_limbs,physical_exponents,error_message, error_length);
  if (precision == 4)
    return run_precision<4>(N, theta_count, phi_count, maximum_m,
        farfield != 0, theta, weights, phi, er_real, er_imag, et_real,
        et_imag, ep_real, ep_imag, radius, wave_number, admittance, boundary,
        q_real, q_imag, q1_real_limb, q1_real_exponent, q1_imag_limb,
        q1_imag_exponent, q2_real_limb, q2_real_exponent, q2_imag_limb,
        q2_imag_exponent, timing, physical_limbs,physical_exponents,error_message, error_length);
  std::snprintf(error_message, error_length, "Unsupported precision code.");
  return -2;
}
