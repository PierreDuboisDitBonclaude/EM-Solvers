#pragma once

#include "swe_native_common.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

namespace swe_points_cpu {

using swe_native::complex;

struct Scratch {
    std::vector<double> j,y,work;
    std::vector<complex> r1,r2;
};

struct ActiveModes {
    std::vector<int> nmin,nmax;
};

inline ActiveModes build_active_modes(
    int N,const double* qreal,const double* qimag) {
    const int M=2*N+1;
    ActiveModes active;
    active.nmin.assign(static_cast<size_t>(M),N+1);
    active.nmax.assign(static_cast<size_t>(M),0);
    for (int n=1;n<=N;++n) {
        for (int mi=0;mi<M;++mi) {
            const size_t mode=static_cast<size_t>(mi)+static_cast<size_t>(M)*(n-1);
            const size_t qi=2*mode;
            if (qreal[qi]!=0.0 || (qimag && qimag[qi]!=0.0)
                || qreal[qi+1]!=0.0 || (qimag && qimag[qi+1]!=0.0)) {
                active.nmin[mi]=std::min(active.nmin[mi],n);
                active.nmax[mi]=std::max(active.nmax[mi],n);
            }
        }
    }
    return active;
}

inline bool spherical_hankel(int N,double x,Scratch& scratch) {
    if (!(x>0.0) || !std::isfinite(x)) return false;
    const int highest=N+1;
    scratch.j.resize(static_cast<size_t>(highest+1));
    scratch.y.resize(static_cast<size_t>(highest+1));
    double* j=scratch.j.data();
    double* y=scratch.y.data();
    const double sx=std::sin(x),cx=std::cos(x);
    j[0]=sx/x;
    y[0]=-cx/x;
    if (highest>=1) {
        j[1]=sx/(x*x)-cx/x;
        y[1]=-cx/(x*x)-sx/x;
    }

    if (x>static_cast<double>(N)+20.0) {
        for (int n=1;n<highest;++n)
            j[n+1]=(2.0*n+1.0)/x*j[n]-j[n-1];
    } else {
        const int L=std::max(highest+32,
            highest+static_cast<int>(1.5*std::sqrt(N+1.0)+16));
        scratch.work.assign(static_cast<size_t>(L+2),0.0);
        double* work=scratch.work.data();
        work[L]=1.0;
        for (int n=L;n>=1;--n) {
            work[n-1]=(2.0*n+1.0)/x*work[n]-work[n+1];
            if (std::abs(work[n-1])>1e200) {
                for (int q=n-1;q<=L+1;++q) work[q]*=1e-200;
            }
        }
        if (work[0]==0.0 || !std::isfinite(work[0])) return false;
        const double scale=j[0]/work[0];
        for (int n=0;n<=highest;++n) j[n]=work[n]*scale;
    }

    for (int n=1;n<highest;++n) {
        y[n+1]=(2.0*n+1.0)/x*y[n]-y[n-1];
        if (!std::isfinite(y[n+1])) return false;
    }
    scratch.r1.resize(static_cast<size_t>(N));
    scratch.r2.resize(static_cast<size_t>(N));
    for (int n=1;n<=N;++n) {
        const complex hm(j[n],y[n]);
        const complex hminus(j[n-1],y[n-1]);
        const complex hplus(j[n+1],y[n+1]);
        scratch.r1[static_cast<size_t>(n-1)]=hm;
        scratch.r2[static_cast<size_t>(n-1)]=
            ((n+1.0)*hminus-static_cast<double>(n)*hplus)/(2.0*n+1.0);
    }
    return true;
}

inline complex negative_i_power(int exponent) {
    switch (exponent&3) {
        case 0: return complex(1.0,0.0);
        case 1: return complex(0.0,-1.0);
        case 2: return complex(-1.0,0.0);
        default: return complex(0.0,1.0);
    }
}

inline void farfield_radial(int N,Scratch& scratch) {
    const double scale=std::sqrt(4.0*std::acos(-1.0));
    scratch.r1.resize(static_cast<size_t>(N));
    scratch.r2.resize(static_cast<size_t>(N));
    for (int n=1;n<=N;++n) {
        scratch.r1[static_cast<size_t>(n-1)]=scale*negative_i_power(n+1);
        scratch.r2[static_cast<size_t>(n-1)]=scale*negative_i_power(n);
    }
}

inline complex read_q(const double* qreal,const double* qimag,size_t index) {
    return complex(qreal[index],qimag ? qimag[index] : 0.0);
}

inline void accumulate_order(
    int n,int mi,int m,int ma,int M,double pn,double dn,double sine,
    double cosine,double kr,bool farfield,const double* alpha,const double* qreal,
    const double* qimag,const std::vector<complex>& r1,
    const std::vector<complex>& r2,complex modal[6]) {

    const size_t mode=static_cast<size_t>(mi+M*(n-1));
    const size_t qi=2*mode;
    const complex q1=read_q(qreal,qimag,qi);
    const complex q2=read_q(qreal,qimag,qi+1);
    const double a=alpha[mode];
    double pn_over_sine=0.0;
    if (std::abs(sine)>1e-12) {
        pn_over_sine=pn/sine;
    } else if (ma==1) {
        pn_over_sine=(cosine>=0.0 ? 1.0 : -1.0)*dn;
    }
    const double vn=m*pn_over_sine;
    const complex iv(0,vn),a1=a*r1[static_cast<size_t>(n-1)],
        a2=a*r2[static_cast<size_t>(n-1)];
    const complex abr1=farfield ? complex(0.0,0.0) : (n*(n+1.0)/kr)*a1;
    modal[0]+=pn*abr1*q2;
    modal[1]+=iv*a1*q1+dn*a2*q2;
    modal[2]+=-dn*a1*q1+iv*a2*q2;
    modal[3]+=pn*abr1*q1;
    modal[4]+=iv*a1*q2+dn*a2*q1;
    modal[5]+=-dn*a1*q2+iv*a2*q1;
}

inline bool evaluate_one(
    int N,int point,const double* radius,const double* theta,const double* phi,
    double k,bool farfield,const double* alpha,const double* qreal,const double* qimag,
    double* output_real,double* output_imag,int output_stride,double* status,
    Scratch& scratch,const ActiveModes* active=nullptr) {

    const int M=2*N+1;
    const double x=k*radius[point];
    if (farfield) {
        farfield_radial(N,scratch);
    } else if (!spherical_hankel(N,x,scratch)) {
        status[point]=1.0;
        return false;
    }
    status[point]=0.0;
    const double sine=std::sin(theta[point]);
    const double cosine=std::cos(theta[point]);
    const complex z(std::cos(phi[point]),std::sin(phi[point]));
    complex positive_phase(1,0);
    AngularScalar diagonal_p=1.0/std::sqrt(2.0),diagonal_d=0.0;
    complex total[6]={};
    for (int ma=0;ma<=N;++ma) {
        const int sign_count=(ma==0 ? 1 : 2);
        const int signed_m[2]={ma,-ma};
        const int signed_mi[2]={N+ma,N-ma};
        int first_active[2]={std::max(1,ma),std::max(1,ma)};
        int last_active[2]={N,N};
        int last_degree=0;
        for (int sign=0;sign<sign_count;++sign) {
            if (active) {
                first_active[sign]=active->nmin[signed_mi[sign]];
                last_active[sign]=active->nmax[signed_mi[sign]];
            }
            if (last_active[sign]>=first_active[sign])
                last_degree=std::max(last_degree,last_active[sign]);
        }
        complex modal[2][6]={};
        AngularScalar p_previous=diagonal_p,d_previous=diagonal_d;
        if (ma>=1) {
            for (int sign=0;sign<sign_count;++sign)
                if (ma>=first_active[sign] && ma<=last_active[sign])
                    accumulate_order(ma,signed_mi[sign],signed_m[sign],ma,M,
                        p_previous,d_previous,sine,cosine,x,farfield,alpha,qreal,qimag,
                        scratch.r1,scratch.r2,modal[sign]);
        }
        if (ma<N && last_degree>=ma+1) {
            const double factor=std::sqrt(2.0*ma+3.0);
            AngularScalar p_current=factor*cosine*p_previous;
            AngularScalar d_current=factor*(-sine*p_previous+cosine*d_previous);
            const int first_degree=ma+1;
            if (first_degree>=1) {
                for (int sign=0;sign<sign_count;++sign)
                    if (first_degree>=first_active[sign]
                            && first_degree<=last_active[sign])
                        accumulate_order(first_degree,signed_mi[sign],signed_m[sign],
                            ma,M,p_current,d_current,sine,cosine,x,farfield,alpha,qreal,qimag,
                            scratch.r1,scratch.r2,modal[sign]);
            }
            for (int n=ma+2;n<=last_degree;++n) {
                const double nn=static_cast<double>(n);
                const double mm=static_cast<double>(ma);
                const double aa=std::sqrt((4.0*nn*nn-1.0)/(nn*nn-mm*mm));
                const double bb=std::sqrt(((2.0*nn+1.0)
                    *((nn-1.0)*(nn-1.0)-mm*mm))
                    /((2.0*nn-3.0)*(nn*nn-mm*mm)));
                const AngularScalar p_next=aa*cosine*p_current-bb*p_previous;
                const AngularScalar d_next=aa*(-sine*p_current+cosine*d_current)
                    -bb*d_previous;
                p_previous=p_current; d_previous=d_current;
                p_current=p_next; d_current=d_next;
                for (int sign=0;sign<sign_count;++sign)
                    if (n>=first_active[sign] && n<=last_active[sign])
                        accumulate_order(n,signed_mi[sign],signed_m[sign],ma,M,
                            p_current,d_current,sine,cosine,x,farfield,alpha,qreal,qimag,
                            scratch.r1,scratch.r2,modal[sign]);
            }
        }
        const complex negative_phase=std::conj(positive_phase);
        for (int component=0;component<6;++component) {
            total[component]+=positive_phase*modal[0][component];
            if (ma>0) total[component]+=negative_phase*modal[1][component];
        }
        if (ma<N) {
            const int next_m=ma+1;
            const double factor=std::sqrt((2.0*next_m+1.0)/(2.0*next_m));
            const AngularScalar next_p=factor*sine*diagonal_p;
            const AngularScalar next_d=factor*(cosine*diagonal_p+sine*diagonal_d);
            diagonal_p=next_p; diagonal_d=next_d;
            positive_phase*=z;
            if ((next_m&31)==0) positive_phase/=std::abs(positive_phase);
        }
    }
    for (int component=0;component<6;++component) {
        const size_t output=static_cast<size_t>(component)*output_stride+point;
        output_real[output]=total[component].real();
        output_imag[output]=total[component].imag();
    }
    return true;
}

} // namespace swe_points_cpu
