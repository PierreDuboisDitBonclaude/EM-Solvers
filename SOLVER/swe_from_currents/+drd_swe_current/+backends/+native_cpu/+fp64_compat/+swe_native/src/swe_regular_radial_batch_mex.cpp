#include "mex.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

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

scaled_number multiply(scaled_number a,double factor) {
    if (a.mantissa==0.0 || factor==0.0) return {0.0,0};
    int exponent=0;
    const double fraction=std::frexp(factor,&exponent);
    return normalise(a.mantissa*fraction,
        a.exponent2+static_cast<std::int64_t>(exponent));
}

scaled_number divide(scaled_number a,double divisor) {
    if (divisor==0.0)
        mexErrMsgIdAndTxt("swe:regularRadialDivision","Division by zero.");
    return multiply(a,1.0/divisor);
}

scaled_number add(scaled_number a,scaled_number b) {
    if (a.mantissa==0.0) return b;
    if (b.mantissa==0.0) return a;
    const std::int64_t exponent=std::max(a.exponent2,b.exponent2);
    const std::int64_t da=a.exponent2-exponent;
    const std::int64_t db=b.exponent2-exponent;
    const double am=da<-1074?0.0:std::ldexp(a.mantissa,static_cast<int>(da));
    const double bm=db<-1074?0.0:std::ldexp(b.mantissa,static_cast<int>(db));
    return normalise(am+bm,exponent);
}

scaled_number subtract(scaled_number a,scaled_number b) {
    b.mantissa=-b.mantissa;
    return add(a,b);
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

void upward_j(double x,int last,std::vector<scaled_number>& values) {
    values.resize(static_cast<std::size_t>(last+1));
    values[0]=stable_j0(x);
    if (last==0) return;
    values[1]=stable_j1(x);
    for (int n=1;n<last;++n)
        values[static_cast<std::size_t>(n+1)]=subtract(
            multiply(values[static_cast<std::size_t>(n)],(2.0*n+1.0)/x),
            values[static_cast<std::size_t>(n-1)]);
}

void miller_j(double x,int last,int extra,std::vector<scaled_number>& values) {
    const int top=last+std::max(extra,32);
    values.assign(static_cast<std::size_t>(last+1),{0.0,0});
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
    const scaled_number factor=normalise(
        numerator.mantissa/denominator.mantissa,
        numerator.exponent2-denominator.exponent2);
    for (scaled_number& value:values) {
        if (value.mantissa==0.0) continue;
        value=normalise(value.mantissa*factor.mantissa,
            value.exponent2+factor.exponent2);
    }
}

double relative_magnitude(scaled_number numerator,scaled_number denominator) {
    if (numerator.mantissa==0.0) return 0.0;
    if (denominator.mantissa==0.0)
        return std::numeric_limits<double>::infinity();
    const std::int64_t delta=numerator.exponent2-denominator.exponent2;
    if (delta>1023) return std::numeric_limits<double>::infinity();
    if (delta<-1074) return 0.0;
    return std::abs(std::ldexp(numerator.mantissa/denominator.mantissa,
        static_cast<int>(delta)));
}

double recurrence_residual(const std::vector<scaled_number>& values,double x) {
    double maximum=0.0;
    for (std::size_t n=1;n+1<values.size();++n) {
        const scaled_number middle=multiply(values[n],(2.0*n+1.0)/x);
        const scaled_number predicted=subtract(middle,values[n-1]);
        const scaled_number residual=subtract(values[n+1],predicted);
        scaled_number denominator=values[n+1];
        if (middle.exponent2>denominator.exponent2) denominator=middle;
        if (values[n-1].exponent2>denominator.exponent2)
            denominator=values[n-1];
        maximum=std::max(maximum,relative_magnitude(residual,denominator));
    }
    return maximum;
}

double scalar(const mxArray* value,const char* name) {
    if (!mxIsDouble(value) || mxIsSparse(value) ||
            mxGetNumberOfElements(value)!=1)
        mexErrMsgIdAndTxt("swe:regularRadialType","%s must be a scalar.",name);
    return mxGetScalar(value);
}

} // namespace

void mexFunction(int nlhs,mxArray* plhs[],int nrhs,const mxArray* prhs[]) {
    if (nrhs<2 || nrhs>3 || nlhs!=3)
        mexErrMsgIdAndTxt("swe:regularRadialUsage",
            "Use [j,j2,diagnostics]=swe_regular_radial_batch_mex(N,kr[,extra]).");
    const double n_value=scalar(prhs[0],"N");
    if (n_value<1.0 || std::floor(n_value)!=n_value || n_value>200000000.0)
        mexErrMsgIdAndTxt("swe:regularRadialOrder","Invalid N.");
    if (!mxIsDouble(prhs[1]) || mxIsSparse(prhs[1]) || mxIsComplex(prhs[1]))
        mexErrMsgIdAndTxt("swe:regularRadialArgument","kr must be real Double.");
    const int N=static_cast<int>(n_value);
    const int last=N+1;
    const int requested_extra=nrhs==3?static_cast<int>(scalar(prhs[2],"extra")):96;
    const mwSize ring_count=mxGetNumberOfElements(prhs[1]);
    if (ring_count<1)
        mexErrMsgIdAndTxt("swe:regularRadialArgument","kr must not be empty.");
    const double* x=mxGetPr(prhs[1]);
    plhs[0]=mxCreateDoubleMatrix(ring_count,N,mxREAL);
    plhs[1]=mxCreateDoubleMatrix(ring_count,N,mxREAL);
    plhs[2]=mxCreateDoubleMatrix(ring_count,7,mxREAL);
    double* output_j=mxGetPr(plhs[0]);
    double* output_j2=mxGetPr(plhs[1]);
    double* diagnostics=mxGetPr(plhs[2]);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic,1)
#endif
    for (long long ring=0;ring<static_cast<long long>(ring_count);++ring) {
        const double value=x[ring];
        if (!(value>0.0) || !std::isfinite(value)) {
            diagnostics[ring]=std::numeric_limits<double>::infinity();
            continue;
        }
        const int extra=std::max(requested_extra,
            static_cast<int>(std::ceil(8.0*std::cbrt(std::max(1.0,value)))));
        const bool forward=value>static_cast<double>(last)+20.0;
        std::vector<scaled_number> j;
        if (forward) upward_j(value,last,j); else miller_j(value,last,extra,j);
        std::int64_t minimum=std::numeric_limits<std::int64_t>::max();
        std::int64_t maximum=std::numeric_limits<std::int64_t>::min();
        double underflow_count=0.0;
        bool overflow=false;
        for (int n=1;n<=N;++n) {
            const scaled_number radial2=divide(subtract(
                multiply(j[static_cast<std::size_t>(n-1)],n+1.0),
                multiply(j[static_cast<std::size_t>(n+1)],n)),2.0*n+1.0);
            bool j_underflow=false,j2_underflow=false;
            const double jd=to_double(j[static_cast<std::size_t>(n)],j_underflow);
            const double j2d=to_double(radial2,j2_underflow);
            output_j[ring+static_cast<long long>(ring_count)*(n-1)]=jd;
            output_j2[ring+static_cast<long long>(ring_count)*(n-1)]=j2d;
            underflow_count+=(j_underflow?1.0:0.0)+(j2_underflow?1.0:0.0);
            overflow=overflow || !std::isfinite(jd) || !std::isfinite(j2d);
            if (j[static_cast<std::size_t>(n)].mantissa!=0.0) {
                minimum=std::min(minimum,j[static_cast<std::size_t>(n)].exponent2);
                maximum=std::max(maximum,j[static_cast<std::size_t>(n)].exponent2);
            }
        }
        diagnostics[ring+ring_count*0]=recurrence_residual(j,value);
        diagnostics[ring+ring_count*1]=static_cast<double>(minimum);
        diagnostics[ring+ring_count*2]=static_cast<double>(maximum);
        diagnostics[ring+ring_count*3]=underflow_count;
        diagnostics[ring+ring_count*4]=forward?1.0:2.0;
        diagnostics[ring+ring_count*5]=static_cast<double>(forward?0:extra);
        diagnostics[ring+ring_count*6]=overflow?1.0:0.0;
    }
}
