#pragma once
#include <qd/dd_real.h>
#include <qd/qd_real.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#if defined(_WIN32)
#include <windows.h>
#if defined(_MSC_VER)
extern "C" __declspec(dllimport) decltype(omp_get_max_threads) omp_get_max_threads;
#endif
#endif
#endif

namespace drd_bor_closed_lu {
inline void retain_openmp_runtime() {
#if defined(_WIN32) && defined(_OPENMP)
  static const bool retained=[](){
    HMODULE module=nullptr;
    if(!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS|GET_MODULE_HANDLE_EX_FLAG_PIN,
        reinterpret_cast<LPCSTR>(&omp_get_max_threads),&module))
      throw std::runtime_error("Could not retain the OpenMP runtime.");
    return true;
  }();
  (void)retained;
#endif
}
template <class R> struct Ops;
template <> struct Ops<dd_real> {
  static void cleanup() {}
  static double value(const dd_real &v) { return to_double(v); }
  static int limbs() { return 2; }
  static void store(const dd_real &v, double *out, std::size_t index,
                    std::size_t stride) {
    if (out) { out[index] = v._hi(); out[index + stride] = v._lo(); }
  }
};
template <> struct Ops<qd_real> {
  static void cleanup() {}
  static double value(const qd_real &v) { return to_double(v); }
  static int limbs() { return 4; }
  static void store(const qd_real &v, double *out, std::size_t index,
                    std::size_t stride) {
    if (out) for (int limb = 0; limb < 4; ++limb)
      out[index + stride * static_cast<std::size_t>(limb)] = v[limb];
  }
};

template <class R> struct C { R r, i; };
template <class R> C<R> add(C<R> a, C<R> b) { return {a.r+b.r,a.i+b.i}; }
template <class R> C<R> sub(C<R> a, C<R> b) { return {a.r-b.r,a.i-b.i}; }
template <class R> C<R> mul(C<R> a, C<R> b) {
  return {a.r*b.r-a.i*b.i,a.r*b.i+a.i*b.r};
}
template <class R> C<R> div(C<R> a, C<R> b) {
  const R denominator=b.r*b.r+b.i*b.i;
  return {(a.r*b.r+a.i*b.i)/denominator,
          (a.i*b.r-a.r*b.i)/denominator};
}
template <class R> double magnitude2(C<R> value) {
  const double real=Ops<R>::value(value.r), imag=Ops<R>::value(value.i);
  return real*real+imag*imag;
}

template <class R>
void solve_one(const double *ar,const double *ai,const double *br,
               const double *bi,std::size_t n,std::size_t matrix_offset,
               std::size_t rhs_offset,C<R> *solution,double &residual) {
  std::vector<C<R>> matrix(n*n), rhs(n);
  for(std::size_t column=0;column<n;++column)
    for(std::size_t row=0;row<n;++row){
      const std::size_t index=matrix_offset+row+n*column;
      matrix[row+n*column]={R(ar[index]),R(ai?ai[index]:0.0)};
    }
  for(std::size_t row=0;row<n;++row){
    const std::size_t index=rhs_offset+row;
    rhs[row]={R(br[index]),R(bi?bi[index]:0.0)};
  }
  for(std::size_t pivot=0;pivot<n;++pivot){
    std::size_t selected=pivot;
    double best=magnitude2(matrix[pivot+n*pivot]);
    for(std::size_t row=pivot+1;row<n;++row){
      const double candidate=magnitude2(matrix[row+n*pivot]);
      if(candidate>best){best=candidate;selected=row;}
    }
    if(best==0.0) throw std::runtime_error("Singular BOR modal matrix.");
    if(selected!=pivot){
      for(std::size_t column=0;column<n;++column)
        std::swap(matrix[pivot+n*column],matrix[selected+n*column]);
      std::swap(rhs[pivot],rhs[selected]);
    }
    for(std::size_t row=pivot+1;row<n;++row){
      const C<R> factor=div(matrix[row+n*pivot],matrix[pivot+n*pivot]);
      matrix[row+n*pivot]=factor;
      for(std::size_t column=pivot+1;column<n;++column)
        matrix[row+n*column]=sub(matrix[row+n*column],
            mul(factor,matrix[pivot+n*column]));
      rhs[row]=sub(rhs[row],mul(factor,rhs[pivot]));
    }
  }
  for(std::size_t reverse=0;reverse<n;++reverse){
    const std::size_t row=n-1-reverse;
    C<R> value=rhs[row];
    for(std::size_t column=row+1;column<n;++column)
      value=sub(value,mul(matrix[row+n*column],solution[column]));
    solution[row]=div(value,matrix[row+n*row]);
  }
  double numerator=0.0,denominator=0.0;
  for(std::size_t row=0;row<n;++row){
    C<R> sum{R(0),R(0)};
    for(std::size_t column=0;column<n;++column){
      const std::size_t index=matrix_offset+row+n*column;
      sum=add(sum,mul({R(ar[index]),R(ai?ai[index]:0.0)},solution[column]));
    }
    const C<R> original{R(br[rhs_offset+row]),R(bi?bi[rhs_offset+row]:0.0)};
    numerator+=magnitude2(sub(sum,original));
    denominator+=magnitude2(original);
  }
  residual=std::sqrt(numerator/(std::max)(denominator,1e-300));
}

template <class R>
int solve(const double *ar,const double *ai,const double *br,const double *bi,
           std::size_t n,std::size_t mode_count,double *xr,double *xi,
           double *xrc,double *xic,double *residual,bool parallel=true){
  const std::size_t stride=n*mode_count;
  retain_openmp_runtime();
  int threads_used=1;std::string failure;
#pragma omp parallel if(parallel && mode_count>1)
  {
#ifdef _OPENMP
#pragma omp single
  threads_used=omp_get_num_threads();
#endif
#pragma omp for schedule(dynamic,1)
  for(std::ptrdiff_t mode=0;mode<static_cast<std::ptrdiff_t>(mode_count);++mode){
    try {
    std::vector<C<R>> solution(n,C<R>{R(0),R(0)});
    double local_residual=0.0;
    solve_one(ar,ai,br,bi,n,static_cast<std::size_t>(mode)*n*n,
              static_cast<std::size_t>(mode)*n,solution.data(),local_residual);
    residual[mode]=local_residual;
    for(std::size_t row=0;row<n;++row){
      const std::size_t index=row+n*static_cast<std::size_t>(mode);
      xr[index]=Ops<R>::value(solution[row].r);
      xi[index]=Ops<R>::value(solution[row].i);
      Ops<R>::store(solution[row].r,xrc,index,stride);
      Ops<R>::store(solution[row].i,xic,index,stride);
    }
    } catch(const std::exception &error) {
#pragma omp critical
      { if(failure.empty())failure=error.what(); }
    }
  }
  Ops<R>::cleanup();
  }
  if(!failure.empty())throw std::runtime_error(failure);
  return threads_used;
}
} // namespace drd_bor_closed_lu
