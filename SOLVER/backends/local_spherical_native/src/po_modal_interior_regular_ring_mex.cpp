#include "mex.h"
#include "swe_angular_core.hpp"
using AngularScalar=swe_angular::Scalar;

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using complex=std::complex<double>;

#ifndef OCTAVE_API_VERSION_NUMBER
void lock_openmp_runtime() {
    static bool locked=false;
    if (!locked) { mexLock(); locked=true; }
}
#else
void lock_openmp_runtime() {}
#endif

struct scaled_number {
    double mantissa;
    std::int64_t exponent2;
};

scaled_number normalise(double mantissa,std::int64_t exponent2) {
    if (mantissa==0.0) return {0.0,0};
    int shift=0;
    const double fraction=std::frexp(mantissa,&shift);
    return {fraction,exponent2+static_cast<std::int64_t>(shift)};
}

scaled_number from_double(double value) {
    if (value==0.0) return {0.0,0};
    int exponent=0;
    return {std::frexp(value,&exponent),exponent};
}

scaled_number multiply(scaled_number value,double factor) {
    if (value.mantissa==0.0 || factor==0.0) return {0.0,0};
    int exponent=0;
    const double fraction=std::frexp(factor,&exponent);
    return normalise(value.mantissa*fraction,
        value.exponent2+static_cast<std::int64_t>(exponent));
}

scaled_number add(scaled_number first,scaled_number second) {
    if (first.mantissa==0.0) return second;
    if (second.mantissa==0.0) return first;
    const std::int64_t exponent=std::max(first.exponent2,second.exponent2);
    const std::int64_t first_delta=first.exponent2-exponent;
    const std::int64_t second_delta=second.exponent2-exponent;
    const double first_mantissa=first_delta<-1074?0.0:
        std::ldexp(first.mantissa,static_cast<int>(first_delta));
    const double second_mantissa=second_delta<-1074?0.0:
        std::ldexp(second.mantissa,static_cast<int>(second_delta));
    return normalise(first_mantissa+second_mantissa,exponent);
}

scaled_number subtract(scaled_number first,scaled_number second) {
    second.mantissa=-second.mantissa;
    return add(first,second);
}

scaled_number divide(scaled_number value,double divisor) {
    return multiply(value,1.0/divisor);
}

double to_double(scaled_number value,bool& underflow) {
    if (value.mantissa==0.0) return 0.0;
    if (value.exponent2>1024)
        return std::copysign(std::numeric_limits<double>::infinity(),value.mantissa);
    if (value.exponent2<-1073) {
        underflow=true;
        return 0.0;
    }
    return std::ldexp(value.mantissa,static_cast<int>(value.exponent2));
}

scaled_number stable_j0(double x) {
    if (x<1.0e-3) {
        const double x2=x*x;
        return from_double(1.0-x2/6.0+x2*x2/120.0-x2*x2*x2/5040.0);
    }
    return divide(from_double(std::sin(x)),x);
}

scaled_number stable_j1(double x) {
    if (x<1.0e-3) {
        const double x2=x*x;
        return from_double(x*(1.0/3.0-x2/30.0+x2*x2/840.0));
    }
    return subtract(divide(from_double(std::sin(x)),x*x),
        divide(from_double(std::cos(x)),x));
}

bool regular_radial(int N,double x,std::vector<double>& radial,
        std::vector<double>& radial_two) {
    if (!(x>0.0) || !std::isfinite(x)) return false;
    const int last=N+1;
    const int extra=std::max(96,
        static_cast<int>(std::ceil(8.0*std::cbrt(std::max(1.0,x)))));
    const int top=last+extra;
    std::vector<scaled_number> values(static_cast<std::size_t>(last+1),{0.0,0});
    scaled_number next{0.0,0};
    scaled_number current{0.5,1};
    for (int n=top;n>=1;--n) {
        if (n<=last) values[static_cast<std::size_t>(n)]=current;
        const scaled_number previous=subtract(
            multiply(current,(2.0*n+1.0)/x),next);
        next=current;
        current=previous;
    }
    values[0]=current;
    const scaled_number exact0=stable_j0(x);
    const scaled_number exact1=stable_j1(x);
    const bool use0=exact0.exponent2>exact1.exponent2 ||
        (exact0.exponent2==exact1.exponent2 &&
            std::abs(exact0.mantissa)>=std::abs(exact1.mantissa));
    const scaled_number denominator=values[use0?0:1];
    const scaled_number numerator=use0?exact0:exact1;
    if (denominator.mantissa==0.0) return false;
    const scaled_number factor=normalise(
        numerator.mantissa/denominator.mantissa,
        numerator.exponent2-denominator.exponent2);
    for (scaled_number& value:values) {
        if (value.mantissa!=0.0)
            value=normalise(value.mantissa*factor.mantissa,
                value.exponent2+factor.exponent2);
    }
    radial.resize(static_cast<std::size_t>(N));
    radial_two.resize(static_cast<std::size_t>(N));
    for (int n=1;n<=N;++n) {
        const scaled_number second=divide(subtract(
            multiply(values[static_cast<std::size_t>(n-1)],n+1.0),
            multiply(values[static_cast<std::size_t>(n+1)],n)),2.0*n+1.0);
        bool underflow=false,second_underflow=false;
        radial[static_cast<std::size_t>(n-1)]=
            to_double(values[static_cast<std::size_t>(n)],underflow);
        radial_two[static_cast<std::size_t>(n-1)]=
            to_double(second,second_underflow);
        if (!std::isfinite(radial[static_cast<std::size_t>(n-1)]) ||
                !std::isfinite(radial_two[static_cast<std::size_t>(n-1)]))
            return false;
    }
    return true;
}

double scalar(const mxArray* value,const char* name) {
    if (!mxIsDouble(value) || mxIsSparse(value) || mxIsComplex(value) ||
            mxGetNumberOfElements(value)!=1)
        mexErrMsgIdAndTxt("drd:modalInteriorRegularType",
            "%s must be a real Double scalar.",name);
    return mxGetScalar(value);
}

complex read_complex(const double* real_value,const double* imag_value,
        std::size_t index) {
    return complex(real_value[index],imag_value?imag_value[index]:0.0);
}

void write_complex(double* real_value,double* imag_value,std::size_t index,
        complex value) {
    real_value[index]=value.real();
    imag_value[index]=value.imag();
}

void accumulate_degree(int n,int m,double p,double d,double sine,double kr,
        double alpha,const std::vector<double>& radial,
        const std::vector<double>& radial_two,complex q1,complex q2,
        bool calculate_electric,complex field[6]) {
    double p_over_sine=0.0;
    if (std::abs(sine)>1.0e-12) p_over_sine=p/sine;
    else if (std::abs(m)==1) p_over_sine=d;
    const complex iv(0.0,m*p_over_sine);
    const double first=radial[static_cast<std::size_t>(n-1)];
    const double second=radial_two[static_cast<std::size_t>(n-1)];
    const double beta=n*(n+1.0)/kr;
    if (calculate_electric) {
        field[0]+=alpha*beta*first*p*q2;
        field[1]+=alpha*(first*iv*q1+second*d*q2);
        field[2]+=alpha*(-first*d*q1+second*iv*q2);
    }
    field[3]+=alpha*beta*first*p*q1;
    field[4]+=alpha*(first*iv*q2+second*d*q1);
    field[5]+=alpha*(-first*d*q2+second*iv*q1);
}

} // namespace

void mexFunction(int nlhs,mxArray* plhs[],int nrhs,const mxArray* prhs[]) {
    lock_openmp_runtime();
    if (nrhs!=9 || nlhs!=8)
        mexErrMsgIdAndTxt("drd:modalInteriorRegularUsage",
            "Use [Hr,Ht,Hp,Er,Et,Ep,status,seconds]=..."
            "(N,k,eta,r,theta,m,Q1,Q2,calculateE).");
    const int N=static_cast<int>(scalar(prhs[0],"N"));
    const double k=scalar(prhs[1],"k");
    const double eta=scalar(prhs[2],"eta");
    const bool calculate_electric=scalar(prhs[8],"calculateE")!=0.0;
    if (N<1 || !(k>0.0) || !(eta>0.0))
        mexErrMsgIdAndTxt("drd:modalInteriorRegularScalar","Invalid scalar input.");
    if (!mxIsDouble(prhs[3]) || !mxIsDouble(prhs[4]) ||
            mxIsComplex(prhs[3]) || mxIsComplex(prhs[4]))
        mexErrMsgIdAndTxt("drd:modalInteriorRegularPoint",
            "r and theta must be real Double arrays.");
    const mwSize point_count=mxGetNumberOfElements(prhs[3]);
    if (point_count<1 || mxGetNumberOfElements(prhs[4])!=point_count)
        mexErrMsgIdAndTxt("drd:modalInteriorRegularPoint",
            "r and theta must have equal nonzero length.");
    if (!mxIsDouble(prhs[5]) || mxIsComplex(prhs[5]))
        mexErrMsgIdAndTxt("drd:modalInteriorRegularModes","m must be real Double.");
    const mwSize mode_count=mxGetNumberOfElements(prhs[5]);
    if (mode_count<1 || mxGetM(prhs[6])!=mode_count || mxGetN(prhs[6])!=N ||
            mxGetM(prhs[7])!=mode_count || mxGetN(prhs[7])!=N)
        mexErrMsgIdAndTxt("drd:modalInteriorRegularCoefficient",
            "Q1 and Q2 must have mode_count rows and N columns.");
    const double* radius=mxGetPr(prhs[3]);
    const double* theta=mxGetPr(prhs[4]);
    const double* m_input=mxGetPr(prhs[5]);
    const double* q1_real=mxGetPr(prhs[6]);
    const double* q1_imag=mxGetPi(prhs[6]);
    const double* q2_real=mxGetPr(prhs[7]);
    const double* q2_imag=mxGetPi(prhs[7]);
    std::vector<int> modes(mode_count);
    for (mwSize index=0;index<mode_count;++index) {
        modes[index]=static_cast<int>(m_input[index]);
        if (m_input[index]!=modes[index] || std::abs(modes[index])>N)
            mexErrMsgIdAndTxt("drd:modalInteriorRegularModes","Invalid m value.");
    }

    for (int output=0;output<6;++output)
        plhs[output]=mxCreateDoubleMatrix(point_count,mode_count,mxCOMPLEX);
    plhs[6]=mxCreateDoubleMatrix(point_count,1,mxREAL);
    double* output_real[6]; double* output_imag[6];
    for (int output=0;output<6;++output) {
        output_real[output]=mxGetPr(plhs[output]);
        output_imag[output]=mxGetPi(plhs[output]);
    }
    double* status=mxGetPr(plhs[6]);
    const double electric_scale=k*std::sqrt(eta);
    const complex magnetic_scale(0.0,-k/std::sqrt(eta));
    const auto started=std::chrono::steady_clock::now();

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic,1)
#endif
    for (long long point=0;point<static_cast<long long>(point_count);++point) {
        const double kr=k*radius[point];
        std::vector<double> radial,radial_two;
        if (!regular_radial(N,kr,radial,radial_two)) {
            status[point]=1.0;
            continue;
        }
        const double sine=std::sin(theta[point]);
        const double cosine=std::cos(theta[point]);
        for (mwSize mode_index=0;mode_index<mode_count;++mode_index) {
            const int m=modes[mode_index];
            const int ma=std::abs(m);
            complex field[6]={};
            AngularScalar p=1.0/std::sqrt(2.0),d=0.0;
            for (int diagonal=1;diagonal<=ma;++diagonal) {
                const double factor=std::sqrt((2.0*diagonal+1.0)/
                    (2.0*diagonal));
                const AngularScalar next_p=factor*sine*p;
                const AngularScalar next_d=factor*(cosine*p+sine*d);
                p=next_p; d=next_d;
            }
            const double parity=(m>0 && (m&1))?-1.0:1.0;
            auto alpha=[&](int n) {
                return parity/std::sqrt(
                    2.0*3.1415926535897932384626433832795*n*(n+1.0));
            };
            auto q=[&](const double* real_value,const double* imag_value,int n) {
                const std::size_t index=mode_index+
                    static_cast<std::size_t>(mode_count)*(n-1);
                return read_complex(real_value,imag_value,index);
            };
            if (ma>=1) accumulate_degree(ma,m,p,d,sine,kr,alpha(ma),
                radial,radial_two,q(q1_real,q1_imag,ma),
                q(q2_real,q2_imag,ma),calculate_electric,field);
            if (ma<N) {
                AngularScalar p_previous=p,d_previous=d;
                const double first_factor=std::sqrt(2.0*ma+3.0);
                AngularScalar p_current=first_factor*cosine*p_previous;
                AngularScalar d_current=first_factor*(-sine*p_previous+
                    cosine*d_previous);
                const int first_degree=ma+1;
                if (first_degree>=1)
                    accumulate_degree(first_degree,m,p_current,d_current,
                        sine,kr,alpha(first_degree),radial,radial_two,
                        q(q1_real,q1_imag,first_degree),
                        q(q2_real,q2_imag,first_degree),
                        calculate_electric,field);
                for (int n=ma+2;n<=N;++n) {
                    const double nn=static_cast<double>(n);
                    const double mm=static_cast<double>(ma);
                    const double a=std::sqrt((4.0*nn*nn-1.0)/(nn*nn-mm*mm));
                    const double b=std::sqrt(((2.0*nn+1.0)*
                        ((nn-1.0)*(nn-1.0)-mm*mm))/
                        ((2.0*nn-3.0)*(nn*nn-mm*mm)));
                    const AngularScalar p_next=a*cosine*p_current-b*p_previous;
                    const AngularScalar d_next=a*(-sine*p_current+
                        cosine*d_current)-b*d_previous;
                    p_previous=p_current; d_previous=d_current;
                    p_current=p_next; d_current=d_next;
                    accumulate_degree(n,m,p_current,d_current,sine,kr,
                        alpha(n),radial,radial_two,
                        q(q1_real,q1_imag,n),q(q2_real,q2_imag,n),
                        calculate_electric,field);
                }
            }
            const std::size_t output_index=point+
                static_cast<std::size_t>(point_count)*mode_index;
            const complex scaled[6]={electric_scale*field[0],
                electric_scale*field[1],electric_scale*field[2],
                magnetic_scale*field[3],magnetic_scale*field[4],
                magnetic_scale*field[5]};
            write_complex(output_real[0],output_imag[0],output_index,scaled[3]);
            write_complex(output_real[1],output_imag[1],output_index,scaled[4]);
            write_complex(output_real[2],output_imag[2],output_index,scaled[5]);
            write_complex(output_real[3],output_imag[3],output_index,scaled[0]);
            write_complex(output_real[4],output_imag[4],output_index,scaled[1]);
            write_complex(output_real[5],output_imag[5],output_index,scaled[2]);
        }
    }
    const std::chrono::duration<double> elapsed=
        std::chrono::steady_clock::now()-started;
    plhs[7]=mxCreateDoubleScalar(elapsed.count());
}
