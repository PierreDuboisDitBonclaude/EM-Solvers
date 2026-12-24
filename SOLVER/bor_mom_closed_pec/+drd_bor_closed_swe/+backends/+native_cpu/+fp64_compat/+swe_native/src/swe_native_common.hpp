#pragma once

#include "mex.h"
#include "swe_angular_core.hpp"
using AngularScalar = swe_angular::Scalar;
#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <vector>

namespace swe_native {

using complex = std::complex<double>;

inline complex read_complex(const mxArray* array, mwIndex index) {
    const double* real_part = mxGetPr(array);
    const double* imag_part = mxGetPi(array);
    return complex(real_part[index], imag_part ? imag_part[index] : 0.0);
}

inline complex read_raw(const double* real_part, const double* imag_part,
                        mwIndex index) {
    return complex(real_part[index], imag_part ? imag_part[index] : 0.0);
}

inline void write_complex(mxArray* array, mwIndex index, const complex& value) {
    mxGetPr(array)[index] = value.real();
    mxGetPi(array)[index] = value.imag();
}

inline void require_double(const mxArray* array, const char* name) {
    if (!mxIsDouble(array) || mxIsSparse(array)) {
        mexErrMsgIdAndTxt("swe:nativeType", "%s must be a full double array.", name);
    }
}

inline void angular_basis_fixed_m(int N, int absolute_m, double theta,
                                  std::vector<double>& p,
                                  std::vector<double>& d) {
    if (absolute_m < 0 || absolute_m > N)
        throw std::invalid_argument("absolute_m must lie in [0,N].");
    p.assign(N+1,0.0); d.assign(N+1,0.0);
    const double x=std::cos(theta),s=std::sin(theta);
    AngularScalar pp=1.0/std::sqrt(2.0),dp=0.0;
    for (int m=1;m<=absolute_m;++m) {
        const double factor=std::sqrt((2.0*m+1.0)/(2.0*m));
        const AngularScalar pn=factor*s*pp;
        const AngularScalar dn=factor*(x*pp+s*dp);
        pp=pn; dp=dn;
    }
    p[absolute_m]=pp.value(); d[absolute_m]=dp.value();
    if (absolute_m==N) return;
    const double factor=std::sqrt(2.0*absolute_m+3.0);
    AngularScalar pc=factor*x*pp,dc=factor*(-s*pp+x*dp);
    p[absolute_m+1]=pc.value(); d[absolute_m+1]=dc.value();
    for (int n=absolute_m+2;n<=N;++n) {
        const double nn=n,mm=absolute_m;
        const double a=std::sqrt((4.0*nn*nn-1.0)/(nn*nn-mm*mm));
        const double b=std::sqrt(((2.0*nn+1.0)*((nn-1.0)*(nn-1.0)-mm*mm))
            /((2.0*nn-3.0)*(nn*nn-mm*mm)));
        const AngularScalar pn=a*x*pc-b*pp;
        const AngularScalar dn=a*(-s*pc+x*dc)-b*dp;
        pp=pc; dp=dc; pc=pn; dc=dn;
        p[n]=pc.value(); d[n]=dc.value();
    }
}

inline void angular_basis(int N, double theta,
                          std::vector<double>& p,
                          std::vector<double>& d) {
    const int stride=N+1;
    p.assign(stride*stride,0.0); d.assign(stride*stride,0.0);
    std::vector<double> pm,dm;
    for (int m=0;m<=N;++m) {
        angular_basis_fixed_m(N,m,theta,pm,dm);
        for (int n=m;n<=N;++n) {
            p[n*stride+m]=pm[n]; d[n*stride+m]=dm[n];
        }
    }
}

inline int signed_order(int row, int N) {
    return row - N;
}

inline double parity(int value) {
    return (std::abs(value) % 2 == 0) ? 1.0 : -1.0;
}

} // namespace swe_native
