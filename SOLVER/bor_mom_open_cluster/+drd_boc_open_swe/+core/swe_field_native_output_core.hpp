#pragma once
#include "swe_field_scaled_native_core.hpp"
#include "swe_field_output_mex.hpp"

namespace drd_swe_output {
template<class R> struct NativeArithmetic {
  using S=drd_swe_field_qd::Scaled<R>;
  static S number(double x) { return S(R(x)); }
  static S limb(double x,long long e) { return S(R(x),e); }
  static S pi() { return S(drd_swe_field_qd::Ops<R>::pi()); }
  static S add(S a,S b) { return drd_swe_field_qd::add(a,b); }
  static S sub(S a,S b) { return drd_swe_field_qd::subtract(a,b); }
  static S neg(S a) { return drd_swe_field_qd::negate(a); }
  static S mul(S a,S b) { return drd_swe_field_qd::multiply(a,b); }
  static S div(S a,S b) { return drd_swe_field_qd::divide(a,b); }
  static S sqrt(S a) { return drd_swe_field_qd::scaled_sqrt(a); }
  static bool zero(S a) { return a.zero(); }
  static bool sincos(S angle,S &s,S &c) {
    if(angle.exponent < -drd_swe_field_qd::Ops<R>::bits() || angle.zero()) {
      s=angle; c=number(1); return true;
    }
    if(angle.exponent>41) return false;
    const R x=drd_swe_field_qd::real_argument(angle);
    s=S(sin(x)); c=S(cos(x)); return true;
  }
  static void grid(double seed,int ts,int p,S out[3]) {
    R direction[3]; drd_swe_field_qd::generated_direction_core(seed,ts,p,direction);
    for(int c=0;c<3;++c) out[c]=S(direction[c]);
  }
  static void store(S a,long long i,long long n,double *m,long long *e) {
    drd_swe_field_qd::store_scaled_value(a,std::size_t(i),std::size_t(n),m,reinterpret_cast<std::int64_t*>(e));
  }
};
template<class R> int run_native(Job &job) {
  drd_swe_runtime::retain_openmp();
  int workers=1;
#ifdef _OPENMP
  workers=job.threads>0?job.threads:omp_get_max_threads();
#else
  if(job.threads>1) throw std::runtime_error("This output kernel was built without OpenMP.");
#endif
  std::vector<int> used(workers,0);
  int failed=0;
#pragma omp parallel for schedule(static) num_threads(workers) reduction(|:failed)
  for(long long p=0;p<job.count;++p) {
#ifdef _OPENMP
    used[omp_get_thread_num()]=1;
#else
    used[0]=1;
#endif
    try {
      if(!point_core<NativeArithmetic<R>>(job.input.data(),p,job.count,job.cfg,job.parts.data(),job.exponents.data())) failed=1;
    } catch(...) { failed=1; }
  }
  if(failed) throw std::runtime_error("Invalid output direction, normal or propagation phase (supported |phase| < 2^41).");
  return int(std::count(used.begin(),used.end(),1));
}
template<class R> bool native_output_call(int nlhs,mxArray **out,int nrhs,const mxArray **in) {
  if(nrhs<1 || !mxIsChar(in[0])) return false;
  try {
    if(nrhs!=6 || nlhs!=4) throw std::runtime_error("Output call requires E, H, metadata, precision and worker count.");
    const int limbs=int(mxGetScalar(in[4]));
    if(limbs!=drd_swe_field_qd::LimbInput<R>::count()) throw std::runtime_error("Invalid output precision.");
    Job job(in[1],in[2],in[3],limbs,int(mxGetScalar(in[5])));
    int used=run_native<R>(job);
    job.outputs(out); out[3]=mxCreateDoubleScalar(used);
  } catch(const std::exception &e) { mexErrMsgIdAndTxt("swe_field:OutputCore","%s",e.what()); }
  return true;
}
} // namespace drd_swe_output
