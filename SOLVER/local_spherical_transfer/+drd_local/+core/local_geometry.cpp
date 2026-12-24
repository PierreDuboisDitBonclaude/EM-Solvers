// Pointwise equivalent of local_current_transport('geometry',...,true).
// Keep strict FP semantics, including ordered sums and error-free products.
#include "mex.h"
#include <cmath>
#include <vector>
#include <algorithm>
#include <limits>
#ifdef _OPENMP
#include <omp.h>
#endif

static const int LMAX = 64;
struct S { double m[LMAX]{}; double e{}; };

static inline bool anym(const S& s, int L) { for (int i = 0; i < L; ++i) if (s.m[i] != 0.0) return true; return false; }
static inline void zero(S& s, int L) { for (int i = 0; i < L; ++i) s.m[i] = 0.0; s.e = 0.0; }

// function s=normalized(v,e,L)
static inline S normalized(double v, double e, int L) {
  S s; for (int i = 0; i < L; ++i) s.m[i] = 0.0; s.e = e;
  if (v == 0.0) { s.e = 0.0; return s; }
  int q; double m = std::frexp(std::fabs(v), &q);
  double sg = (v > 0.0) ? 1.0 : ((v < 0.0) ? -1.0 : 0.0);
  s.m[0] = sg * m; s.e = e + (double)q;
  return s;
}

// function a=add(a,b)
static inline S add(S a, const S& b, int L) {
  if (!anym(a, L)) return b;
  if (!anym(b, L)) return a;
  S bb = b;
  if (a.e < bb.e) { S t = a; a = bb; bb = t; }
  double d = a.e - bb.e;
  if (d > 53.0 * L + 4.0) return a;
  double terms[2 * LMAX];
  for (int i = 0; i < L; ++i) terms[i] = a.m[i];
  for (int i = 0; i < L; ++i) terms[L + i] = std::ldexp(bb.m[i], -(int)d);
  for (int i = 0; i < L; ++i) a.m[i] = 0.0;
  for (int k = 0; k < 2 * L; ++k) {
    double t = terms[k];
    if (t == 0.0) continue;
    for (int i = 0; i < L; ++i) {
      double s = a.m[i] + t; double v = s - a.m[i];
      t = (a.m[i] - (s - v)) + (t - v); a.m[i] = s;
      if (t == 0.0) break;
    }
  }
  int first = -1;
  for (int i = 0; i < L; ++i) if (a.m[i] != 0.0) { first = i; break; }
  if (first < 0) a.e = 0.0;
  else {
    int q; std::frexp(std::fabs(a.m[first]), &q);
    for (int i = 0; i < L; ++i) a.m[i] = std::ldexp(a.m[i], -q);
    a.e = a.e + (double)q;
  }
  return a;
}

// function result=product(a,b)   (L = numel(a.m))
static inline S product(const S& a, const S& b, int L) {
  S result; zero(result, L);
  for (int i = 0; i < L; ++i) {
    if (a.m[i] == 0.0) continue;
    for (int j = 0; j < L; ++j) {
      if (b.m[j] == 0.0) continue;
      double v = a.m[i] * b.m[j]; const double splitter = 134217729.0;
      double t = splitter * a.m[i]; double ah = t - (t - a.m[i]); double al = a.m[i] - ah;
      t = splitter * b.m[j]; double bh = t - (t - b.m[j]); double bl = b.m[j] - bh;
      double residual = ((ah * bh - v) + ah * bl + al * bh) + al * bl;
      result = add(result, normalized(v, a.e + b.e, L), L);
      result = add(result, normalized(residual, a.e + b.e, L), L);
    }
  }
  return result;
}

// function value=ordered_sum(components,exponents,L)   (stabile absteigende Sortierung wie Octave sort)
static inline S ordered_sum(const double* comp, const double* ex, int n, int L) {
  std::vector<S> terms(n); std::vector<double> order(n); std::vector<int> idx(n);
  for (int j = 0; j < n; ++j) {
    terms[j] = normalized(comp[j], ex[j], L);
    order[j] = terms[j].e;
    if (comp[j] == 0.0) order[j] = -std::numeric_limits<double>::infinity();
    idx[j] = j;
  }
  std::stable_sort(idx.begin(), idx.end(), [&](int x, int y) { return order[x] > order[y]; });
  S value = normalized(0.0, 0.0, L);
  for (int j = 0; j < n; ++j) value = add(value, terms[idx[j]], L);
  return value;
}

static inline double sum_lr(const S& s, int L) { double ac = 0.0; for (int i = 0; i < L; ++i) ac += s.m[i]; return ac; }

void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
  if (nrhs != 5 || nlhs != 4 || !mxIsDouble(prhs[0]) || mxIsSparse(prhs[0]) ||
      mxGetNumberOfElements(prhs[0])<5 || !mxIsDouble(prhs[1]) || mxIsSparse(prhs[1])) mexErrMsgIdAndTxt("local_geometry:Args", "transport, welle_m, welle_e, pruefen [, threads]");
  const double* w = mxGetPr(prhs[0]);
  const mwSize nw = mxGetNumberOfElements(prhs[0]);
  for (int i=0; i<4; ++i)
    if (!std::isfinite(w[i]) || w[i]<1 || w[i]>2147483647 || w[i]!=std::floor(w[i]))
      mexErrMsgIdAndTxt("local_geometry:Shape","Invalid dimensions.");
  const int ns = (int)w[0], nt = (int)w[1], K = (int)w[2];
  const long long total = (long long)w[3];
  if(K>LMAX/2) mexErrMsgIdAndTxt("local_geometry:Limbs","Invalid component count.");
  const int L = std::max(4, 2 * K);
  if (L > LMAX) mexErrMsgIdAndTxt("local_geometry:Limbs", "Zu viele Teilzahlen (L > 64).");
  if (ns<1 || nt<1 || K<1 || total!=7LL*ns+3LL*nt+16 || (long long)nw != 5 + total * 4LL * K) mexErrMsgIdAndTxt("local_geometry:Shape", "Transportvektor passt nicht.");
  const double* A = w + 5;   // a(row,col) = A[row + total*col], 0-basiert
  auto a = [&](long long row, int col) { return A[row + total * (long long)col]; };
  const int nwm = (int)mxGetNumberOfElements(prhs[1]);
  S wave; zero(wave, L);
  { const double* wm = mxGetPr(prhs[1]); for (int i = 0; i < nwm && i < L; ++i) wave.m[i] = wm[i]; wave.e = mxGetScalar(prhs[2]); }
  const bool fixed = mxGetScalar(prhs[3]) != 0.0;
  int threads = 0; if (nrhs > 4) threads = (int)mxGetScalar(prhs[4]);
#ifdef _OPENMP
  if (!threads) threads = omp_get_max_threads();
#endif
  const long long nr = (long long)ns + nt;
  std::vector<S> val(nr * 3);
  std::vector<int> code(nr, 0);
  // Drehung lokal: normalized(double(j==c),0,L)
  S rot[3][3];
  for (int j = 0; j < 3; ++j) for (int c = 0; c < 3; ++c) rot[j][c] = normalized(j == c ? 1.0 : 0.0, 0.0, L);
  double largest_all = -std::numeric_limits<double>::infinity();   // 'geometry' (alle Werte ungleich null)
  double largest_val = -std::numeric_limits<double>::infinity();   // validate (gleiche Menge)
#pragma omp parallel for num_threads(threads) schedule(dynamic, 64)
  for (long long row = 0; row < nr; ++row) {
    long long start = 0, count = ns, point = row;
    if (row >= ns) { start = 7LL * ns + 12; count = nt; point = row - ns; }
    S rel[3];
    for (int j = 0; j < 3; ++j) {
      const long long p = start + point + count * j;   // Zeile des Punkts
      const long long c = 7LL * ns + j;                 // Zeile des Zentrums
      std::vector<double> comp(2 * K), ex(2 * K);
      for (int q = 0; q < K; ++q) { comp[q] = a(p, q); comp[K + q] = -a(c, q); ex[q] = a(p, 2 * K + q); ex[K + q] = a(c, 2 * K + q); }
      rel[j] = ordered_sum(comp.data(), ex.data(), 2 * K, L);
    }
    for (int c = 0; c < 3; ++c) {
      S value; zero(value, L);
      for (int j = 0; j < 3; ++j) value = add(value, product(rel[j], rot[j][c], L), L);
      val[row * 3 + c] = value;

    }
    if (fixed) {
      double emax = -std::numeric_limits<double>::infinity(), emin = std::numeric_limits<double>::infinity(); bool any = false;
      for (int c = 0; c < 3; ++c) if (anym(val[row * 3 + c], L)) { any = true; emax = std::max(emax, val[row * 3 + c].e); emin = std::min(emin, val[row * 3 + c].e); }
      if (any) {
        if (emax - emin > 398.0) { code[row] = 1; }
        else {
          S square = normalized(0.0, 0.0, L);
          for (int c = 0; c < 3; ++c) square = add(square, product(val[row * 3 + c], val[row * 3 + c], L), L);
          double half = std::floor(square.e / 2.0);
          S radius = normalized(std::sqrt(std::ldexp(sum_lr(square, L), (int)(square.e - 2.0 * half))), half, L);
          S argument = product(wave, radius, L);
          if (argument.e < -399.0 || argument.e > 40.0) code[row] = 2;
        }
      }
    }
  }
  for (const auto& v : val) if (anym(v,L)) largest_all=std::max(largest_all,v.e);
  largest_val = largest_all;
  int fehler = 0;
  {
    for (long long row = 0; row < nr; ++row) if (code[row]) { fehler = code[row]; break; }
    if (!fehler) {
      for (long long row = 0; row < nr && !fehler; ++row)
        for (int c = 0; c < 3; ++c)
          if (anym(val[row * 3 + c], L) && largest_val - val[row * 3 + c].e > 450.0) { fehler = 3; break; }
    }
  }
  double shift = 0.0;
  if (std::isfinite(largest_all) && std::fabs(largest_all) > 256.0) shift = largest_all;
  plhs[0] = mxCreateDoubleMatrix(ns, 3, mxREAL);
  plhs[1] = mxCreateDoubleMatrix(nt, 3, mxREAL);
  double* os = mxGetPr(plhs[0]); double* ot = mxGetPr(plhs[1]);
#pragma omp parallel for num_threads(threads) schedule(static)
  for (long long row = 0; row < nr; ++row)
    for (int c = 0; c < 3; ++c) {
      const S& v = val[row * 3 + c];
      double x = std::ldexp(sum_lr(v, L), (int)(v.e - shift));
      if (row < ns) os[row + (long long)ns * c] = x; else ot[(row - ns) + (long long)nt * c] = x;
    }
  plhs[2] = mxCreateDoubleScalar(shift);
  plhs[3] = mxCreateDoubleScalar((double)fehler);

}
