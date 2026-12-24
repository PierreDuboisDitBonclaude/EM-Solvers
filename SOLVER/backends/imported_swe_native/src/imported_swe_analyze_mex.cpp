#include "mex.h"
#include "swe_angular_core.hpp"
using AngularScalar = swe_angular::Scalar;
#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using complex_value = std::complex<double>;

static complex_value read_value(const double* real_part,
                                const double* imag_part, mwIndex index) {
    return complex_value(real_part[index], imag_part ? imag_part[index] : 0.0);
}

static double parity(int value) {
    return (std::abs(value) % 2 == 0) ? 1.0 : -1.0;
}

static double polar_v(int m, double sine, double cosine,
                      double p, double derivative) {
    if (std::abs(sine) > 64.0*std::numeric_limits<double>::epsilon())
        return static_cast<double>(m)*p/sine;
    return static_cast<double>(m)*cosine*derivative;
}

static void require_double(const mxArray* input) {
    if (!mxIsDouble(input) || mxIsSparse(input))
        mexErrMsgIdAndTxt("imported_swe_native:Type",
            "All native projection inputs must be full double arrays.");
}

void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
#ifdef IMPORTED_SWE_LOCK_OPENMP
    static bool runtime_locked = false;
    if (!runtime_locked) { mexLock(); runtime_locked = true; }
#endif
    if (nrhs != 11 || nlhs != 1)
        mexErrMsgIdAndTxt("imported_swe_native:Usage",
            "Inputs: Cr,Ctheta,Cphi,theta,alpha,r1,r2,beta,k,etaAdmit,radius.");
    for (int index=0; index<nrhs; ++index) require_double(prhs[index]);
    const mwSize* dimensions = mxGetDimensions(prhs[0]);
    const int M = static_cast<int>(dimensions[0]);
    const int T = static_cast<int>(dimensions[1]);
    const int N = (M-1)/2;
    if (M != 2*N+1 || mxGetNumberOfElements(prhs[1]) != static_cast<mwSize>(M*T)
        || mxGetNumberOfElements(prhs[2]) != static_cast<mwSize>(M*T)
        || mxGetNumberOfElements(prhs[3]) != static_cast<mwSize>(T)
        || mxGetNumberOfElements(prhs[4]) != static_cast<mwSize>(M*N)
        || mxGetNumberOfElements(prhs[5]) != static_cast<mwSize>(N)
        || mxGetNumberOfElements(prhs[6]) != static_cast<mwSize>(N)
        || mxGetNumberOfElements(prhs[7]) != static_cast<mwSize>(N))
        mexErrMsgIdAndTxt("imported_swe_native:Shape",
            "Native projection input dimensions are inconsistent.");

    const double* cr_r=mxGetPr(prhs[0]); const double* cr_i=mxGetPi(prhs[0]);
    const double* ct_r=mxGetPr(prhs[1]); const double* ct_i=mxGetPi(prhs[1]);
    const double* cp_r=mxGetPr(prhs[2]); const double* cp_i=mxGetPi(prhs[2]);
    const double* theta=mxGetPr(prhs[3]);
    const double* alpha=mxGetPr(prhs[4]);
    const double* r1_r=mxGetPr(prhs[5]); const double* r1_i=mxGetPi(prhs[5]);
    const double* r2_r=mxGetPr(prhs[6]); const double* r2_i=mxGetPi(prhs[6]);
    const double* beta=mxGetPr(prhs[7]);
    const double k=mxGetScalar(prhs[8]);
    const double eta_admit=mxGetScalar(prhs[9]);
    const double radius=mxGetScalar(prhs[10]);
    const bool farfield = mxIsInf(radius);
    const mwSize qdims[3]={2,static_cast<mwSize>(M),static_cast<mwSize>(N)};
    plhs[0]=mxCreateNumericArray(3,qdims,mxDOUBLE_CLASS,mxCOMPLEX);
    double* q_real=mxGetPr(plhs[0]);
    double* q_imag=mxGetPi(plhs[0]);
    const double integration_scale=std::sqrt(eta_admit)/k;

#pragma omp parallel for schedule(dynamic,1)
    for (int source_row=0; source_row<M; ++source_row) {
        const int m=source_row-N;
        const int ma=std::abs(m);
        if (ma>N) continue;
        std::vector<complex_value> s1(N+1),s2(N+1);
        for (int t=0; t<T; ++t) {
            const mwIndex sample=source_row+static_cast<mwIndex>(M)*t;
            const complex_value cr=read_value(cr_r,cr_i,sample);
            const complex_value ct=read_value(ct_r,ct_i,sample);
            const complex_value cp=read_value(cp_r,cp_i,sample);
            if (cr==complex_value(0.0,0.0) && ct==complex_value(0.0,0.0)
                    && cp==complex_value(0.0,0.0)) continue;
            const double cosine=std::cos(theta[t]);
            const double sine=std::sin(theta[t]);
            AngularScalar p=1.0/std::sqrt(2.0),d=0.0;
            for (int order=1; order<=ma; ++order) {
                const double factor=std::sqrt((2.0*order+1.0)/(2.0*order));
                const AngularScalar next_p=factor*sine*p;
                const AngularScalar next_d=factor*(cosine*p+sine*d);
                p=next_p; d=next_d;
            }
            auto accumulate=[&](int n,double pn,double dn) {
                if (n<1) return;
                const mwIndex mode=source_row+static_cast<mwIndex>(M)*(n-1);
                const complex_value r1=read_value(r1_r,r1_i,n-1);
                const complex_value r2=read_value(r2_r,r2_i,n-1);
                const double a=alpha[mode];
                const double v=polar_v(m,sine,cosine,pn,dn);
                s1[n] += a*r1*(complex_value(0.0,v)*ct-dn*cp);
                s2[n] += a*beta[n-1]*r1*pn*cr
                    + a*r2*(dn*ct+complex_value(0.0,v)*cp);
            };
            accumulate(ma,p,d);
            if (ma<N) {
                const double factor=std::sqrt(2.0*ma+3.0);
                AngularScalar previous_p=p,previous_d=d;
                AngularScalar current_p=factor*cosine*previous_p;
                AngularScalar current_d=factor*(-sine*previous_p+cosine*previous_d);
                accumulate(ma+1,current_p,current_d);
                for (int n=ma+2; n<=N; ++n) {
                    const double nn=static_cast<double>(n);
                    const double mm=static_cast<double>(ma);
                    const double a=std::sqrt((4.0*nn*nn-1.0)/(nn*nn-mm*mm));
                    const double b=std::sqrt(((2.0*nn+1.0)
                        *((nn-1.0)*(nn-1.0)-mm*mm))
                        /((2.0*nn-3.0)*(nn*nn-mm*mm)));
                    const AngularScalar next_p=a*cosine*current_p-b*previous_p;
                    const AngularScalar next_d=a*(-sine*current_p+cosine*current_d)
                        -b*previous_d;
                    previous_p=current_p; previous_d=current_d;
                    current_p=next_p; current_d=next_d;
                    accumulate(n,current_p,current_d);
                }
            }
        }
        const int target_row=M-1-source_row;
        const int target_m=target_row-N;
        const double factor=integration_scale*parity(target_m);
        for (int n=std::max(1,ma); n<=N; ++n) {
            const complex_value r1=read_value(r1_r,r1_i,n-1);
            const complex_value r2=read_value(r2_r,r2_i,n-1);
            const complex_value denominator1=r1*r1;
            complex_value denominator2=r2*r2;
            if (!farfield)
                denominator2 += (static_cast<double>(n)*(n+1)/(k*radius*k*radius))*r1*r1;
            const mwIndex base=2*(target_row+static_cast<mwIndex>(M)*(n-1));
            const complex_value q1=factor*s1[n]/denominator1;
            const complex_value q2=factor*s2[n]/denominator2;
            q_real[base]=q1.real(); q_imag[base]=q1.imag();
            q_real[base+1]=q2.real(); q_imag[base+1]=q2.imag();
        }
    }
}
