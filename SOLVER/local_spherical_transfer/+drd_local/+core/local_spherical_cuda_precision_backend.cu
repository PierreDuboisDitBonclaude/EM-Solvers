#include "local_spherical_cuda_expansion.cuh"

#include <cuda_runtime.h>
#include <cstdio>

#ifdef _WIN32
#define DRD_EXPORT extern "C" __declspec(dllexport)
#else
#define DRD_EXPORT extern "C"
#endif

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


template <int L> __device__ __forceinline__ C<L> cfrom(double r, double i) {
  return cfromxy(xfrom<L>(r), xfrom<L>(i));
}

template <int L>
__device__ void regular_values(int N, const X<L> &argument, S<L> *j,
                               S<L> *work, int work_count) {
  const int highest = N + 1;
  X<L> sine, cosine;
  xsincos(argument, sine, cosine);
  const X<L> argument_squared = xmul(argument, argument);
  j[0] = sfromx(xdiv(sine, argument));
  j[1] = sfromx(xsub(xdiv(sine, argument_squared), xdiv(cosine, argument)));
  if (xvisible(argument) > double(N) + 20.0) {
    for (int n = 1; n < highest; ++n)
      j[n + 1] = ssub(smulx(j[n], xdiv(xfrom<L>(double(2*n + 1)), argument)),
                       j[n - 1]);
    return;
  }
  for (int i = 0; i < work_count; ++i) work[i] = szero<L>();
  const int limit = work_count - 2;
  work[limit] = sfromx(xfrom<L>(1.0));
  for (int n = limit; n >= 1; --n)
    work[n - 1] = ssub(smulx(work[n],
        xdiv(xfrom<L>(double(2*n + 1)), argument)), work[n + 1]);
  const S<L> normalization = sdiv(j[0], work[0]);
  for (int n = 0; n <= highest; ++n) j[n] = smul(work[n], normalization);
}

template <int L>
__device__ __noinline__ void geometry(const double *xyz, int point,
    int count, const double *center, S<L> &radius, X<L> &st, X<L> &ct,
    X<L> &cp, X<L> &sp, bool target=false) {
  const S<L> x = input_xyz<L>(point,0,count,target,true);
  const S<L> y = input_xyz<L>(point,1,count,target,true);
  const S<L> z = input_xyz<L>(point,2,count,target,true);
  const S<L> rho = sroot(sadd(smul(x,x),smul(y,y)));
  radius = sroot(sadd(smul(rho,rho),smul(z,z)));
  st = sunscale(sdiv(rho, radius)); ct = sunscale(sdiv(z, radius));
  if (xvisible(rho.m) == 0.0) { cp = xfrom<L>(1.0); sp = xzero<L>(); }
  else { cp = sunscale(sdiv(x, rho)); sp = sunscale(sdiv(y, rho)); }
}

template <int L>
__global__ void source_radial_kernel(int N, int source_count, int ring_count,
    const double *xyz, const int *offsets, const double *center,
    double wave_number, bool second_kind, C<L> *radial, C<L> *radial_two,
    S<L> *j_storage, S<L> *y_storage, S<L> *work_storage, int work_count) {
  const int ring = blockIdx.x * blockDim.x + threadIdx.x;
  if (ring >= ring_count) return;
  S<L> radius; X<L>  st, ct, cp, sp;
  geometry<L>(xyz, offsets[ring], source_count, center, radius, st, ct, cp, sp);
  S<L> *j = j_storage + static_cast<size_t>(ring)*(N + 2);
  S<L> *y = y_storage + static_cast<size_t>(ring)*(N + 2);
  S<L> *work = work_storage + static_cast<size_t>(ring)*work_count;
  const X<L> argument = sunscale(smul(input_s<L>(wire_physics()), radius));
  regular_values(N, argument, j, work, work_count);
  X<L> sine, cosine; xsincos(argument, sine, cosine);
  const X<L> argument_squared = xmul(argument, argument);
  y[0] = sfromx(xneg(xdiv(cosine, argument)));
  y[1] = sfromx(xsub(xneg(xdiv(cosine, argument_squared)),
                     xdiv(sine, argument)));
  for (int n = 1; n <= N; ++n)
    y[n + 1] = ssub(smulx(y[n], xdiv(xfrom<L>(double(2*n + 1)), argument)),
                         y[n - 1]);
  const X<L> sign = xfrom<L>(second_kind ? -1.0 : 1.0);
  for (int n = 1; n <= N; ++n) {
    const S<L> jd = sdivx(ssub(smulx(j[n - 1], xfrom<L>(double(n + 1))),
        smulx(j[n + 1], xfrom<L>(double(n)))), xfrom<L>(double(2*n + 1)));
    const S<L> yd = sdivx(ssub(smulx(y[n - 1], xfrom<L>(double(n + 1))),
        smulx(y[n + 1], xfrom<L>(double(n)))), xfrom<L>(double(2*n + 1)));
    const size_t slot = static_cast<size_t>(ring)*N + n - 1;
    radial[slot] = {j[n], smulx(y[n], sign)};
    radial_two[slot] = {jd, smulx(yd, sign)};
  }
}

template <int L>
__global__ void target_radial_kernel(int N, int target_count,
    const double *xyz, const double *center, double wave_number,
    S<L> *radial, S<L> *radial_two, S<L> *j_storage,
    S<L> *work_storage, int work_count) {
  const int point = blockIdx.x * blockDim.x + threadIdx.x;
  if (point >= target_count) return;
  S<L> radius; X<L>  st, ct, cp, sp;
  geometry<L>(xyz, point, target_count, center, radius, st, ct, cp, sp,true);
  S<L> *j = j_storage + static_cast<size_t>(point)*(N + 2);
  S<L> *work = work_storage + static_cast<size_t>(point)*work_count;
  regular_values(N, sunscale(smul(input_s<L>(wire_physics()), radius)), j, work, work_count);
  for (int n = 1; n <= N; ++n) {
    const size_t slot = static_cast<size_t>(point)*N + n - 1;
    radial[slot] = j[n];
    radial_two[slot] = sdivx(ssub(
        smulx(j[n - 1], xfrom<L>(double(n + 1))),
        smulx(j[n + 1], xfrom<L>(double(n)))),
        xfrom<L>(double(2*n + 1)));
  }
}

template <int L>
__device__ __forceinline__ S<L> angular_v(const S<L> &p, const S<L> &d,
    int m, const X<L> &sine, const X<L> &cosine) {
  if (xvisible(sine) == 0.0) {
    if (abs(m) != 1) return szero<L>();
    return smulx(d, xfrom<L>(double(xvisible(cosine) < 0.0 ? -m : m)));
  }
  return smulx(p, xdiv(xfrom<L>(double(m)), sine));
}

template <int L>
__device__ __forceinline__ X<L> alpha_value(int n, int m) {
  X<L> value = xdiv(xfrom<L>(1.0), xsqrt(xmul(xscale(xpi<L>(), 2.0),
      xfrom<L>(double(n*(n + 1))))));
  if (m > 0 && (m & 1)) value = xneg(value);
  return value;
}

template <int L>
__device__ void source_spectrum(int start, int end, int source_count, int m,
    const double *xyz, const double *jr, const double *ji,
    const double *weights, const double *center, C<L> &sum_r,
    C<L> &sum_t, C<L> &sum_p, S<L> &radius, X<L> &st, X<L> &ct) {
  sum_r = czero<L>(); sum_t = czero<L>(); sum_p = czero<L>();
  for (int point = start; point < end; ++point) {
    S<L> point_radius; X<L>  point_st, point_ct, cp, sp;
    geometry<L>(xyz, point, source_count, center,
                point_radius, point_st, point_ct, cp, sp);
    if (point == start) { radius = point_radius; st = point_st; ct = point_ct; }
    const C<L> jx=input_j<L>(point,0,true), jy=input_j<L>(point,1,true),
               jz=input_j<L>(point,2,true);
    const C<L> cr = cadd(cadd(cmulx(jx, xmul(point_st, cp)),
        cmulx(jy, xmul(point_st, sp))), cmulx(jz, point_ct));
    const C<L> ct_value = cadd(cadd(cmulx(jx, xmul(point_ct, cp)),
        cmulx(jy, xmul(point_ct, sp))), cmulx(jz, xneg(point_st)));
    const C<L> cp_value = cadd(cmulx(jx, xneg(sp)), cmulx(jy, cp));
    const C<L> phase = cpow(cfromxy(cp, xneg(sp)), m);
    const S<L> weight = input_s<L>(6*source_count+point);
    sum_r = cadd(sum_r, cmuls(cmul(cr, phase), weight));
    sum_t = cadd(sum_t, cmuls(cmul(ct_value, phase), weight));
    sum_p = cadd(sum_p, cmuls(cmul(cp_value, phase), weight));
  }
}

template <int L>
__device__ __noinline__ void project_degree(int N, int mode_index,
    int mode_count, int ring, int n, int m, const X<L> &argument,
    const X<L> &sine, const X<L> &cosine, const S<L> &p, const S<L> &d,
    const C<L> &jr, const C<L> &jt, const C<L> &jp,
    const C<L> *radial, const C<L> *radial_two, C<L> *q1, C<L> *q2) {
  if (n < 1 || n > N) return;
  const S<L> v = angular_v(p, d, m, sine, cosine);
  const C<L> first = cadd(cmul(cmuls(jt, v), cfrom<L>(0.0, -1.0)),
                          cneg(cmuls(jp, d)));
  const size_t qslot = static_cast<size_t>(mode_index) +
                       static_cast<size_t>(mode_count)*(n - 1);
  const size_t rslot = static_cast<size_t>(ring)*N + n - 1;
  q1[qslot] = cadd(q1[qslot], cmul(first, radial[rslot]));
  const C<L> radial_current = cmulx(cmuls(jr, p),
      xdiv(xfrom<L>(double(n*(n + 1))), argument));
  const C<L> tangent = cadd(cmuls(jt, d),
      cmul(cmuls(jp, v), cfrom<L>(0.0, -1.0)));
  q2[qslot] = cadd(q2[qslot], cadd(cmul(radial_current, radial[rslot]),
                                   cmul(tangent, radial_two[rslot])));
}

template <int L> __device__ __forceinline__ void store_scaled(
    const S<L> &value, size_t index, size_t count, double *limbs,
    long long *exponents) {
#pragma unroll
  for (int limb = 0; limb < L; ++limb) {
    const size_t slot = index + count*limb;
    limbs[slot] = value.m.v[limb]; exponents[slot] = value.e;
  }
}

template <int L>
__global__ void projection_kernel(int N, int source_count, int ring_count,
    int mode_count, const double *xyz, const double *current_real,
    const double *current_imag, const double *weights, const int *offsets,
    const double *center, const double *input_m, double wave_number,
    double impedance, double q1r, double q1i, double q2r, double q2i,
    const C<L> *radial, const C<L> *radial_two, C<L> *q1, C<L> *q2,
    double *q1_real, double *q1_imag, double *q2_real, double *q2_imag,
    double *q1rl, long long *q1re, double *q1il, long long *q1ie,
    double *q2rl, long long *q2re, double *q2il, long long *q2ie) {
  const int mode_index = blockIdx.x * blockDim.x + threadIdx.x;
  if (mode_index >= mode_count) return;
  const int m = -int(input_m[mode_index]);
  const int absolute_m = abs(m);
  for (int n = 1; n <= N; ++n) {
    const size_t slot = static_cast<size_t>(mode_index) +
                        static_cast<size_t>(mode_count)*(n - 1);
    q1[slot] = czero<L>(); q2[slot] = czero<L>();
  }
  for (int ring = 0; ring < ring_count; ++ring) {
    C<L> jr, jt, jp; S<L> radius; X<L>  sine, cosine;
    source_spectrum<L>(offsets[ring], offsets[ring + 1], source_count, m,
        xyz, current_real, current_imag, weights, center,
        jr, jt, jp, radius, sine, cosine);
    const X<L> argument = sunscale(smul(input_s<L>(wire_physics()), radius));
    S<L> previous_p = sfromx(xdiv(xfrom<L>(1.0), xsqrt(xfrom<L>(2.0))));
    S<L> previous_d = szero<L>();
    for (int order = 1; order <= absolute_m; ++order) {
      const X<L> factor = xsqrt(xdiv(xfrom<L>(double(2*order + 1)),
                                      xfrom<L>(double(2*order))));
      const S<L> next_p = smulx(previous_p, xmul(factor, sine));
      const S<L> next_d = smulx(sadd(smulx(previous_p, cosine),
                                     smulx(previous_d, sine)), factor);
      previous_p = next_p; previous_d = next_d;
    }
    if (absolute_m >= 1)
      project_degree<L>(N, mode_index, mode_count, ring, absolute_m, m,
          argument, sine, cosine, previous_p, previous_d, jr, jt, jp,
          radial, radial_two, q1, q2);
    if (absolute_m >= N) continue;
    const X<L> first_factor = xsqrt(xfrom<L>(double(2*absolute_m + 3)));
    S<L> current_p = smulx(previous_p, xmul(first_factor, cosine));
    S<L> current_d = smulx(sadd(smulx(previous_p, xneg(sine)),
        smulx(previous_d, cosine)), first_factor);
    project_degree<L>(N, mode_index, mode_count, ring, absolute_m + 1, m,
        argument, sine, cosine, current_p, current_d, jr, jt, jp,
        radial, radial_two, q1, q2);
    for (int n = absolute_m + 2; n <= N; ++n) {
      const X<L> nn=xfrom<L>(double(n)), mm=xfrom<L>(double(absolute_m));
      const X<L> nn2=xmul(nn,nn), mm2=xmul(mm,mm);
      const X<L> a=xsqrt(xdiv(xsub(xscale(nn2,4.0),xfrom<L>(1.0)),
                                  xsub(nn2,mm2)));
      const X<L> nm1=xfrom<L>(double(n-1));
      const X<L> b=xsqrt(xdiv(xmul(xfrom<L>(double(2*n+1)),
          xsub(xmul(nm1,nm1),mm2)),xmul(xfrom<L>(double(2*n-3)),
          xsub(nn2,mm2))));
      const S<L> next_p=ssub(smulx(current_p,xmul(a,cosine)),
                              smulx(previous_p,b));
      const S<L> next_d=ssub(smulx(sadd(smulx(current_p,xneg(sine)),
          smulx(current_d,cosine)),a),smulx(previous_d,b));
      previous_p=current_p; previous_d=current_d;
      current_p=next_p; current_d=next_d;
      project_degree<L>(N, mode_index, mode_count, ring, n, m, argument,
          sine, cosine, current_p, current_d, jr, jt, jp,
          radial, radial_two, q1, q2);
    }
  }
  const C<L> first_factor = input_c<L>(wire_physics()+2);
  const C<L> second_factor = input_c<L>(wire_physics()+3);
  const S<L> common = sneg(smul(input_s<L>(wire_physics()),sroot(input_s<L>(wire_physics()+1))));
  const size_t value_count = static_cast<size_t>(mode_count)*N;
  for (int n = max(1, absolute_m); n <= N; ++n) {
    const size_t slot = static_cast<size_t>(mode_index) +
                        static_cast<size_t>(mode_count)*(n - 1);
    const S<L> scale = smulx(common, alpha_value<L>(n, m));
    q1[slot] = cmul(cmuls(q1[slot], scale), first_factor);
    q2[slot] = cmul(cmuls(q2[slot], scale), second_factor);
    q1_real[slot]=svisible(q1[slot].r); q1_imag[slot]=svisible(q1[slot].i);
    q2_real[slot]=svisible(q2[slot].r); q2_imag[slot]=svisible(q2[slot].i);
    store_scaled(q1[slot].r,slot,value_count,q1rl,q1re);
    store_scaled(q1[slot].i,slot,value_count,q1il,q1ie);
    store_scaled(q2[slot].r,slot,value_count,q2rl,q2re);
    store_scaled(q2[slot].i,slot,value_count,q2il,q2ie);
  }
}

template <int L>
__device__ __noinline__ void evaluate_degree(int N, int point,
    int target_count, int mode_index, int mode_count, int n, int m,
    const S<L> &radius, const X<L> &sine, const X<L> &cosine,
    const S<L> &p, const S<L> &d, const C<L> &phase, double wave_number,
    const S<L> *radial, const S<L> *radial_two, const C<L> *q1,
    const C<L> *q2, C<L> &er, C<L> &et, C<L> &ep, C<L> &hr,
    C<L> &ht, C<L> &hp) {
  if (n < 1 || n > N) return;
  const S<L> v=angular_v(p,d,m,sine,cosine);
  const C<L> phase_alpha=cmulx(phase,alpha_value<L>(n,m));
  const size_t qslot=static_cast<size_t>(mode_index)+
                     static_cast<size_t>(mode_count)*(n-1);
  const size_t rslot=static_cast<size_t>(point)*N+n-1;
  const S<L> beta=smulx(radial[rslot],xdiv(xfrom<L>(double(n*(n+1))),
      sunscale(smul(input_s<L>(wire_physics()),radius))));
  const C<L> first=q1[qslot], second=q2[qslot];
  er=cadd(er,cmul(phase_alpha,cmuls(cmuls(second,p),beta)));
  hr=cadd(hr,cmul(phase_alpha,cmuls(cmuls(first,p),beta)));
  const C<L> iv_first=cmul(cmuls(first,v),cfrom<L>(0.0,1.0));
  const C<L> iv_second=cmul(cmuls(second,v),cfrom<L>(0.0,1.0));
  et=cadd(et,cmul(phase_alpha,cadd(cmuls(iv_first,radial[rslot]),
      cmuls(cmuls(second,d),radial_two[rslot]))));
  ep=cadd(ep,cmul(phase_alpha,cadd(cneg(cmuls(cmuls(first,d),radial[rslot])),
      cmuls(iv_second,radial_two[rslot]))));
  ht=cadd(ht,cmul(phase_alpha,cadd(cmuls(iv_second,radial[rslot]),
      cmuls(cmuls(first,d),radial_two[rslot]))));
  hp=cadd(hp,cmul(phase_alpha,cadd(cneg(cmuls(cmuls(second,d),radial[rslot])),
      cmuls(iv_first,radial_two[rslot]))));
}

template <int L>
__global__ void evaluation_kernel(int N, int target_count, int mode_count,
    const double *xyz, const double *center, const double *input_m,
    double wave_number, double impedance, const S<L> *radial,
    const S<L> *radial_two, const C<L> *q1, const C<L> *q2,
    double *e_real, double *e_imag, double *h_real, double *h_imag,
    double *fl,long long *fe) {
  const int point=blockIdx.x*blockDim.x+threadIdx.x;
  if(point>=target_count)return;
  S<L> radius; X<L> sine,cosine,cp,sp;
  geometry<L>(xyz,point,target_count,center,radius,sine,cosine,cp,sp,true);
  C<L> er=czero<L>(),et=czero<L>(),ep=czero<L>();
  C<L> hr=czero<L>(),ht=czero<L>(),hp=czero<L>();
  for(int mode_index=0;mode_index<mode_count;++mode_index){
    const int m=-int(input_m[mode_index]); const int am=abs(m);
    const C<L> phase=cpow(cfromxy(cp,sp),m);
    S<L> pp=sfromx(xdiv(xfrom<L>(1.0),xsqrt(xfrom<L>(2.0))));
    S<L> pd=szero<L>();
    for(int order=1;order<=am;++order){
      const X<L> factor=xsqrt(xdiv(xfrom<L>(double(2*order+1)),
                                    xfrom<L>(double(2*order))));
      const S<L> np=smulx(pp,xmul(factor,sine));
      const S<L> nd=smulx(sadd(smulx(pp,cosine),smulx(pd,sine)),factor);
      pp=np;pd=nd;
    }
    if(am>=1)evaluate_degree<L>(N,point,target_count,mode_index,mode_count,
        am,m,radius,sine,cosine,pp,pd,phase,wave_number,radial,radial_two,
        q1,q2,er,et,ep,hr,ht,hp);
    if(am>=N)continue;
    const X<L> ff=xsqrt(xfrom<L>(double(2*am+3)));
    S<L> cpv=smulx(pp,xmul(ff,cosine));
    S<L> cdv=smulx(sadd(smulx(pp,xneg(sine)),smulx(pd,cosine)),ff);
    evaluate_degree<L>(N,point,target_count,mode_index,mode_count,am+1,m,
        radius,sine,cosine,cpv,cdv,phase,wave_number,radial,radial_two,
        q1,q2,er,et,ep,hr,ht,hp);
    for(int n=am+2;n<=N;++n){
      const X<L> nn=xfrom<L>(double(n)),mm=xfrom<L>(double(am));
      const X<L> nn2=xmul(nn,nn),mm2=xmul(mm,mm);
      const X<L> a=xsqrt(xdiv(xsub(xscale(nn2,4.0),xfrom<L>(1.0)),xsub(nn2,mm2)));
      const X<L> nm1=xfrom<L>(double(n-1));
      const X<L> b=xsqrt(xdiv(xmul(xfrom<L>(double(2*n+1)),xsub(xmul(nm1,nm1),mm2)),
          xmul(xfrom<L>(double(2*n-3)),xsub(nn2,mm2))));
      const S<L> np=ssub(smulx(cpv,xmul(a,cosine)),smulx(pp,b));
      const S<L> nd=ssub(smulx(sadd(smulx(cpv,xneg(sine)),smulx(cdv,cosine)),a),
                              smulx(pd,b));
      pp=cpv;pd=cdv;cpv=np;cdv=nd;
      evaluate_degree<L>(N,point,target_count,mode_index,mode_count,n,m,
          radius,sine,cosine,cpv,cdv,phase,wave_number,radial,radial_two,
          q1,q2,er,et,ep,hr,ht,hp);
    }
  }
  const S<L> es=smul(input_s<L>(wire_physics()),sroot(input_s<L>(wire_physics()+1)));
  const C<L> hs={szero<L>(),sneg(sdiv(input_s<L>(wire_physics()),sroot(input_s<L>(wire_physics()+1))))};
  er=cmuls(er,es);et=cmuls(et,es);ep=cmuls(ep,es);
  hr=cmul(hr,hs);ht=cmul(ht,hs);hp=cmul(hp,hs);
  const C<L> ex=cadd(cadd(cmulx(er,xmul(sine,cp)),cmulx(et,xmul(cosine,cp))),cmulx(ep,xneg(sp)));
  const C<L> ey=cadd(cadd(cmulx(er,xmul(sine,sp)),cmulx(et,xmul(cosine,sp))),cmulx(ep,cp));
  const C<L> ez=cadd(cmulx(er,cosine),cmulx(et,xneg(sine)));
  const C<L> hx=cadd(cadd(cmulx(hr,xmul(sine,cp)),cmulx(ht,xmul(cosine,cp))),cmulx(hp,xneg(sp)));
  const C<L> hy=cadd(cadd(cmulx(hr,xmul(sine,sp)),cmulx(ht,xmul(cosine,sp))),cmulx(hp,cp));
  const C<L> hz=cadd(cmulx(hr,cosine),cmulx(ht,xneg(sine)));
  const C<L> electric[3]={ex,ey,ez},magnetic[3]={hx,hy,hz};
  for(int component=0;component<3;++component){
    const size_t slot=static_cast<size_t>(point)+static_cast<size_t>(target_count)*component;
    e_real[slot]=svisible(electric[component].r);e_imag[slot]=-svisible(electric[component].i);
    h_real[slot]=svisible(magnetic[component].r);h_imag[slot]=-svisible(magnetic[component].i);
    const size_t count=3*target_count,block=count*L;
    store_scaled(electric[component].r,slot,count,fl,fe);
    store_scaled(sneg(electric[component].i),slot,count,fl+block,fe+block);
    store_scaled(magnetic[component].r,slot,count,fl+2*block,fe+2*block);
    store_scaled(sneg(magnetic[component].i),slot,count,fl+3*block,fe+3*block);
  }
}

int cuda_error(char *message,int length,const char *operation,cudaError_t status){
  std::snprintf(message,length,"%s failed: %s",operation,cudaGetErrorString(status));
  return int(status)+1;
}

template <int L>
int run_precision(int N,int source_count,int target_count,int ring_count,
    int mode_count,const double *source_xyz,const double *current_real,
    const double *current_imag,const double *weights,const int *offsets,
    const double *target_xyz,const double *center,const double *input_m,
    int hankel_family,double q1r,double q1i,double q2r,double q2i,
    double wave_number,double impedance,double *e_real,double *e_imag,
    double *h_real,double *h_imag,double *q1_real,double *q1_imag,
    double *q2_real,double *q2_imag,double *q1rl,long long *q1re,
    double *q1il,long long *q1ie,double *q2rl,long long *q2re,
    double *q2il,long long *q2ie,double *timing,char *message,int length,
    const double *wire,long long wire_count,double *field_limbs,long long *field_exponents){
  const int work_count=N+3+((53*L+16)>96?(53*L+16):96);
  const size_t sc=source_count,tc=target_count,mc=static_cast<size_t>(mode_count)*N;
  double *sx=nullptr,*cr=nullptr,*ci=nullptr,*w=nullptr,*tx=nullptr,*cen=nullptr,*mv=nullptr;
  int *off=nullptr; C<L>*sr=nullptr,*sd=nullptr,*q1=nullptr,*q2=nullptr;
  S<L>*sj=nullptr,*sy=nullptr,*sw=nullptr,*tr=nullptr,*td=nullptr,*tj=nullptr,*tw=nullptr;
  double *er=nullptr,*ei=nullptr,*hr=nullptr,*hi=nullptr,*a1=nullptr,*b1=nullptr,*a2=nullptr,*b2=nullptr;
  double *l1r=nullptr,*l1i=nullptr,*l2r=nullptr,*l2i=nullptr,*dw=nullptr,*fl=nullptr;
  long long *fe=nullptr;
  long long *e1r=nullptr,*e1i=nullptr,*e2r=nullptr,*e2i=nullptr;
  cudaEvent_t start=nullptr,stop=nullptr; cudaError_t status=cudaSuccess;
#define TRY(call) do{status=(call);if(status!=cudaSuccess)goto cleanup;}while(0)
#define ALLOC(p,n) TRY(cudaMalloc(&(p),(n)*sizeof(*(p))))
#define COPY(p,s,n) TRY(cudaMemcpy((p),(s),(n)*sizeof(*(p)),cudaMemcpyHostToDevice))
  ALLOC(dw,wire_count);COPY(dw,wire,wire_count);
  TRY(cudaMemcpyToSymbol(current_wire,&dw,sizeof(double*)));
  ALLOC(fl,tc*3*L*4);ALLOC(fe,tc*3*L*4);
  ALLOC(sx,sc*3);ALLOC(cr,sc*3);ALLOC(ci,sc*3);ALLOC(w,sc);ALLOC(off,ring_count+1);
  ALLOC(tx,tc*3);ALLOC(cen,3);ALLOC(mv,mode_count);ALLOC(sr,static_cast<size_t>(ring_count)*N);
  ALLOC(sd,static_cast<size_t>(ring_count)*N);ALLOC(sj,static_cast<size_t>(ring_count)*(N+2));
  ALLOC(sy,static_cast<size_t>(ring_count)*(N+2));ALLOC(sw,static_cast<size_t>(ring_count)*work_count);
  ALLOC(tr,tc*N);ALLOC(td,tc*N);ALLOC(tj,tc*(N+2));ALLOC(tw,tc*work_count);
  ALLOC(q1,mc);ALLOC(q2,mc);ALLOC(er,tc*3);ALLOC(ei,tc*3);ALLOC(hr,tc*3);ALLOC(hi,tc*3);
  ALLOC(a1,mc);ALLOC(b1,mc);ALLOC(a2,mc);ALLOC(b2,mc);
  ALLOC(l1r,mc*L);ALLOC(e1r,mc*L);ALLOC(l1i,mc*L);ALLOC(e1i,mc*L);
  ALLOC(l2r,mc*L);ALLOC(e2r,mc*L);ALLOC(l2i,mc*L);ALLOC(e2i,mc*L);
  COPY(sx,source_xyz,sc*3);COPY(cr,current_real,sc*3);COPY(ci,current_imag,sc*3);
  COPY(w,weights,sc);COPY(off,offsets,ring_count+1);COPY(tx,target_xyz,tc*3);
  COPY(cen,center,3);COPY(mv,input_m,mode_count);
  TRY(cudaEventCreate(&start));TRY(cudaEventCreate(&stop));TRY(cudaEventRecord(start));
  source_radial_kernel<L><<<(ring_count+31)/32,32>>>(N,source_count,ring_count,sx,off,cen,
      wave_number,hankel_family==2,sr,sd,sj,sy,sw,work_count);
  projection_kernel<L><<<(mode_count+31)/32,32>>>(N,source_count,ring_count,mode_count,
      sx,cr,ci,w,off,cen,mv,wave_number,impedance,q1r,q1i,q2r,q2i,sr,sd,q1,q2,
      a1,b1,a2,b2,l1r,e1r,l1i,e1i,l2r,e2r,l2i,e2i);
  target_radial_kernel<L><<<(target_count+31)/32,32>>>(N,target_count,tx,cen,wave_number,
      tr,td,tj,tw,work_count);
  evaluation_kernel<L><<<(target_count+31)/32,32>>>(N,target_count,mode_count,tx,cen,mv,
      wave_number,impedance,tr,td,q1,q2,er,ei,hr,hi,fl,fe);
  TRY(cudaGetLastError());TRY(cudaEventRecord(stop));TRY(cudaEventSynchronize(stop));
  {float milliseconds=0;TRY(cudaEventElapsedTime(&milliseconds,start,stop));timing[0]=1e-3*milliseconds;}
  TRY(cudaMemcpy(e_real,er,tc*3*sizeof(double),cudaMemcpyDeviceToHost));
  TRY(cudaMemcpy(e_imag,ei,tc*3*sizeof(double),cudaMemcpyDeviceToHost));
  TRY(cudaMemcpy(h_real,hr,tc*3*sizeof(double),cudaMemcpyDeviceToHost));
  TRY(cudaMemcpy(h_imag,hi,tc*3*sizeof(double),cudaMemcpyDeviceToHost));
  TRY(cudaMemcpy(q1_real,a1,mc*sizeof(double),cudaMemcpyDeviceToHost));TRY(cudaMemcpy(q1_imag,b1,mc*sizeof(double),cudaMemcpyDeviceToHost));
  TRY(cudaMemcpy(q2_real,a2,mc*sizeof(double),cudaMemcpyDeviceToHost));TRY(cudaMemcpy(q2_imag,b2,mc*sizeof(double),cudaMemcpyDeviceToHost));
  TRY(cudaMemcpy(q1rl,l1r,mc*L*sizeof(double),cudaMemcpyDeviceToHost));TRY(cudaMemcpy(q1re,e1r,mc*L*sizeof(long long),cudaMemcpyDeviceToHost));
  TRY(cudaMemcpy(q1il,l1i,mc*L*sizeof(double),cudaMemcpyDeviceToHost));TRY(cudaMemcpy(q1ie,e1i,mc*L*sizeof(long long),cudaMemcpyDeviceToHost));
  TRY(cudaMemcpy(q2rl,l2r,mc*L*sizeof(double),cudaMemcpyDeviceToHost));TRY(cudaMemcpy(q2re,e2r,mc*L*sizeof(long long),cudaMemcpyDeviceToHost));
  TRY(cudaMemcpy(q2il,l2i,mc*L*sizeof(double),cudaMemcpyDeviceToHost));TRY(cudaMemcpy(q2ie,e2i,mc*L*sizeof(long long),cudaMemcpyDeviceToHost));
  TRY(cudaMemcpy(field_limbs,fl,tc*3*L*4*sizeof(double),cudaMemcpyDeviceToHost));
  TRY(cudaMemcpy(field_exponents,fe,tc*3*L*4*sizeof(long long),cudaMemcpyDeviceToHost));
cleanup:
  cudaFree(dw);cudaFree(fl);cudaFree(fe);
  cudaFree(sx);cudaFree(cr);cudaFree(ci);cudaFree(w);cudaFree(off);cudaFree(tx);cudaFree(cen);cudaFree(mv);
  cudaFree(sr);cudaFree(sd);cudaFree(sj);cudaFree(sy);cudaFree(sw);cudaFree(tr);cudaFree(td);cudaFree(tj);cudaFree(tw);
  cudaFree(q1);cudaFree(q2);cudaFree(er);cudaFree(ei);cudaFree(hr);cudaFree(hi);cudaFree(a1);cudaFree(b1);cudaFree(a2);cudaFree(b2);
  cudaFree(l1r);cudaFree(e1r);cudaFree(l1i);cudaFree(e1i);cudaFree(l2r);cudaFree(e2r);cudaFree(l2i);cudaFree(e2i);
  if(start)cudaEventDestroy(start);if(stop)cudaEventDestroy(stop);
  if(status!=cudaSuccess)return cuda_error(message,length,"CUDA local spherical transfer",status);
  return 0;
#undef TRY
#undef ALLOC
#undef COPY
}
}

DRD_EXPORT int local_spherical_cuda_transport_run(int precision,int N,
    int source_count,int target_count,int ring_count,int mode_count,
    const double *source_xyz,const double *current_real,const double *current_imag,
    const double *weights,const int *offsets,const double *target_xyz,
    const double *center,const double *input_m,int hankel_family,
    double q1r,double q1i,double q2r,double q2i,double wave_number,double impedance,
    double *e_real,double *e_imag,double *h_real,double *h_imag,
    double *q1_real,double *q1_imag,double *q2_real,double *q2_imag,
    double *q1rl,long long *q1re,double *q1il,long long *q1ie,
    double *q2rl,long long *q2re,double *q2il,long long *q2ie,
    double *timing,char *message,int length,
    const double *wire,long long wire_count,double *field_limbs,long long *field_exponents){
  if(precision==1)return run_precision<1>(N,source_count,target_count,ring_count,mode_count,
      source_xyz,current_real,current_imag,weights,offsets,target_xyz,center,input_m,hankel_family,
      q1r,q1i,q2r,q2i,wave_number,impedance,e_real,e_imag,h_real,h_imag,q1_real,q1_imag,q2_real,q2_imag,
      q1rl,q1re,q1il,q1ie,q2rl,q2re,q2il,q2ie,timing,message,length,wire,wire_count,field_limbs,field_exponents);
  if(precision==2)return run_precision<2>(N,source_count,target_count,ring_count,mode_count,
      source_xyz,current_real,current_imag,weights,offsets,target_xyz,center,input_m,hankel_family,
      q1r,q1i,q2r,q2i,wave_number,impedance,e_real,e_imag,h_real,h_imag,q1_real,q1_imag,q2_real,q2_imag,
      q1rl,q1re,q1il,q1ie,q2rl,q2re,q2il,q2ie,timing,message,length,wire,wire_count,field_limbs,field_exponents);
  if(precision==4)return run_precision<4>(N,source_count,target_count,ring_count,mode_count,
      source_xyz,current_real,current_imag,weights,offsets,target_xyz,center,input_m,hankel_family,
      q1r,q1i,q2r,q2i,wave_number,impedance,e_real,e_imag,h_real,h_imag,q1_real,q1_imag,q2_real,q2_imag,
      q1rl,q1re,q1il,q1ie,q2rl,q2re,q2il,q2ie,timing,message,length,wire,wire_count,field_limbs,field_exponents);
  std::snprintf(message,length,"Unsupported precision code %d",precision);return -1;
}
