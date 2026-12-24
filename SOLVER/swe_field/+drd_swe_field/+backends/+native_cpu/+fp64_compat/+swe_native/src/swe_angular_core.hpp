#pragma once
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define SWE_ANGULAR_HD __host__ __device__
#else
#define SWE_ANGULAR_HD
#endif

namespace swe_angular {
// Scaled FP64 only inside the angular recurrence; compat physics stays double.
struct Scalar {
    double mantissa;
    std::int64_t exponent2;
    SWE_ANGULAR_HD Scalar(double value=0.0) : mantissa(0.0), exponent2(0) {
        int shift=0;
        mantissa=::frexp(value,&shift);
        exponent2=shift;
    }
    SWE_ANGULAR_HD static Scalar normalized(double value,std::int64_t exponent) {
        Scalar result(value);
        if (value!=0.0) result.exponent2+=exponent;
        return result;
    }
    SWE_ANGULAR_HD double value() const {
        if (mantissa==0.0 || exponent2 < -1074) return 0.0;
        if (exponent2 > 1024) return ::copysign(HUGE_VAL,mantissa);
        return ::ldexp(mantissa,static_cast<int>(exponent2));
    }
    SWE_ANGULAR_HD operator double() const { return value(); }
};

SWE_ANGULAR_HD inline Scalar operator*(double factor,Scalar value) {
    const Scalar f(factor);
    return Scalar::normalized(f.mantissa*value.mantissa,f.exponent2+value.exponent2);
}
SWE_ANGULAR_HD inline Scalar operator*(Scalar value,double factor) {
    return factor*value;
}
SWE_ANGULAR_HD inline Scalar operator+(Scalar a,Scalar b) {
    if (a.mantissa==0.0) return b;
    if (b.mantissa==0.0) return a;
    const std::int64_t e=a.exponent2>b.exponent2?a.exponent2:b.exponent2;
    const std::int64_t da=a.exponent2-e,db=b.exponent2-e;
    const double am=da < -1074 ? 0.0 : ::ldexp(a.mantissa,static_cast<int>(da));
    const double bm=db < -1074 ? 0.0 : ::ldexp(b.mantissa,static_cast<int>(db));
    return Scalar::normalized(am+bm,e);
}
SWE_ANGULAR_HD inline Scalar operator-(Scalar a,Scalar b) {
    b.mantissa=-b.mantissa;
    return a+b;
}
} // namespace swe_angular
#undef SWE_ANGULAR_HD

