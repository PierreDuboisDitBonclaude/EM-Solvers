#include "mex.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

struct scaled_number {
    double mantissa;
    std::int64_t exponent2;
};

scaled_number normalise(double mantissa, std::int64_t exponent2) {
    if (mantissa == 0.0) return {0.0, 0};
    int shift = 0;
    const double fraction = std::frexp(mantissa, &shift);
    return {fraction, exponent2 + static_cast<std::int64_t>(shift)};
}

scaled_number from_double(double value) {
    if (value == 0.0) return {0.0, 0};
    int exponent = 0;
    return {std::frexp(value, &exponent), exponent};
}

scaled_number multiply(scaled_number value, double factor) {
    if (value.mantissa == 0.0 || factor == 0.0) return {0.0, 0};
    int exponent = 0;
    const double fraction = std::frexp(factor, &exponent);
    return normalise(value.mantissa*fraction,
        value.exponent2 + static_cast<std::int64_t>(exponent));
}

scaled_number product(scaled_number first, scaled_number second) {
    if (first.mantissa == 0.0 || second.mantissa == 0.0) return {0.0, 0};
    return normalise(first.mantissa*second.mantissa,
        first.exponent2 + second.exponent2);
}

scaled_number add(scaled_number first, scaled_number second) {
    if (first.mantissa == 0.0) return second;
    if (second.mantissa == 0.0) return first;
    const std::int64_t exponent = std::max(first.exponent2, second.exponent2);
    const std::int64_t shift_first = first.exponent2 - exponent;
    const std::int64_t shift_second = second.exponent2 - exponent;
    const double a = shift_first < -1074 ? 0.0 :
        std::ldexp(first.mantissa, static_cast<int>(shift_first));
    const double b = shift_second < -1074 ? 0.0 :
        std::ldexp(second.mantissa, static_cast<int>(shift_second));
    return normalise(a + b, exponent);
}

scaled_number subtract(scaled_number first, scaled_number second) {
    second.mantissa = -second.mantissa;
    return add(first, second);
}

scaled_number divide(scaled_number numerator, scaled_number denominator) {
    if (denominator.mantissa == 0.0)
        mexErrMsgIdAndTxt("imported_swe_native:RadialDivision",
            "Scaled radial normalization failed.");
    return normalise(numerator.mantissa/denominator.mantissa,
        numerator.exponent2 - denominator.exponent2);
}

double stable_j0(double x) {
    if (x < 1.0e-3) {
        const double x2 = x*x;
        return 1.0 - x2/6.0 + x2*x2/120.0 - x2*x2*x2/5040.0;
    }
    return std::sin(x)/x;
}

double stable_j1(double x) {
    if (x < 1.0e-3) {
        const double x2 = x*x;
        return x*(1.0/3.0 - x2/30.0 + x2*x2/840.0);
    }
    return std::sin(x)/(x*x) - std::cos(x)/x;
}

void upward_j(double x, int last, std::vector<scaled_number>& values) {
    values.assign(static_cast<std::size_t>(last + 1), {0.0, 0});
    values[0] = from_double(stable_j0(x));
    if (last == 0) return;
    values[1] = from_double(stable_j1(x));
    for (int n=1; n<last; ++n)
        values[static_cast<std::size_t>(n + 1)] = subtract(
            multiply(values[static_cast<std::size_t>(n)], (2.0*n + 1.0)/x),
            values[static_cast<std::size_t>(n - 1)]);
}

void miller_j(double x, int last, int extra,
              std::vector<scaled_number>& values) {
    const int top = last + std::max(extra, 32);
    values.assign(static_cast<std::size_t>(last + 1), {0.0, 0});
    scaled_number next{0.0, 0};
    scaled_number current{0.5, 1};
    for (int n=top; n>=1; --n) {
        if (n <= last) values[static_cast<std::size_t>(n)] = current;
        const scaled_number previous = subtract(
            multiply(current, (2.0*n + 1.0)/x), next);
        next = current;
        current = previous;
    }
    values[0] = current;
    const scaled_number exact0 = from_double(stable_j0(x));
    const scaled_number exact1 = from_double(stable_j1(x));
    const bool use0 = exact0.exponent2 > exact1.exponent2 ||
        (exact0.exponent2 == exact1.exponent2 &&
         std::abs(exact0.mantissa) >= std::abs(exact1.mantissa));
    const scaled_number factor = divide(use0 ? exact0 : exact1,
        values[use0 ? 0 : 1]);
    for (scaled_number& value : values) value = product(value, factor);
}

void upward_y(double x, int last, std::vector<scaled_number>& values) {
    values.assign(static_cast<std::size_t>(last + 1), {0.0, 0});
    values[0] = from_double(-std::cos(x)/x);
    if (last == 0) return;
    values[1] = from_double(-std::cos(x)/(x*x) - std::sin(x)/x);
    for (int n=1; n<last; ++n)
        values[static_cast<std::size_t>(n + 1)] = subtract(
            multiply(values[static_cast<std::size_t>(n)], (2.0*n + 1.0)/x),
            values[static_cast<std::size_t>(n - 1)]);
}

double to_double(scaled_number value, double& underflow, double& overflow) {
    if (value.mantissa == 0.0) return 0.0;
    if (value.exponent2 > 1024) {
        overflow += 1.0;
        return std::copysign(std::numeric_limits<double>::infinity(),
            value.mantissa);
    }
    if (value.exponent2 < -1073) {
        underflow += 1.0;
        return 0.0;
    }
    return std::ldexp(value.mantissa, static_cast<int>(value.exponent2));
}

double relative_magnitude(scaled_number numerator, scaled_number denominator) {
    if (numerator.mantissa == 0.0) return 0.0;
    if (denominator.mantissa == 0.0)
        return std::numeric_limits<double>::infinity();
    const std::int64_t delta = numerator.exponent2 - denominator.exponent2;
    if (delta > 1023) return std::numeric_limits<double>::infinity();
    if (delta < -1074) return 0.0;
    return std::abs(std::ldexp(numerator.mantissa/denominator.mantissa,
        static_cast<int>(delta)));
}

double residual(const std::vector<scaled_number>& values, double x) {
    double maximum = 0.0;
    for (std::size_t n=1; n + 1<values.size(); ++n) {
        const scaled_number middle = multiply(values[n], (2.0*n + 1.0)/x);
        const scaled_number predicted = subtract(middle, values[n - 1]);
        const scaled_number difference = subtract(values[n + 1], predicted);
        scaled_number scale = values[n + 1];
        if (middle.exponent2 > scale.exponent2) scale = middle;
        if (values[n - 1].exponent2 > scale.exponent2) scale = values[n - 1];
        maximum = std::max(maximum, relative_magnitude(difference, scale));
    }
    return maximum;
}

std::string text(const mxArray* value) {
    if (!mxIsChar(value))
        mexErrMsgIdAndTxt("imported_swe_native:RadialFamily",
            "The radial family must be j, y, h1 or h2.");
    char* source = mxArrayToString(value);
    if (!source) mexErrMsgIdAndTxt("imported_swe_native:RadialFamily",
        "Could not read the radial family.");
    std::string result(source);
    mxFree(source);
    return result;
}

double scalar(const mxArray* value, const char* name) {
    if (!mxIsDouble(value) || mxIsSparse(value) || mxIsComplex(value) ||
            mxGetNumberOfElements(value) != 1)
        mexErrMsgIdAndTxt("imported_swe_native:RadialType",
            "%s must be a real double scalar.", name);
    return mxGetScalar(value);
}

} // namespace

void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
#ifdef IMPORTED_SWE_LOCK_OPENMP
    static bool runtime_locked = false;
    if (!runtime_locked) { mexLock(); runtime_locked = true; }
#endif
    if (nrhs != 3 || nlhs != 3)
        mexErrMsgIdAndTxt("imported_swe_native:RadialUsage",
            "Use [z,z2,diagnostics]=imported_swe_radial_mex(family,N,x).");
    const std::string family = text(prhs[0]);
    if (family != "j" && family != "y" && family != "h1" && family != "h2")
        mexErrMsgIdAndTxt("imported_swe_native:RadialFamily",
            "The radial family must be j, y, h1 or h2.");
    const double n_value = scalar(prhs[1], "N");
    const double x = scalar(prhs[2], "x");
    if (n_value < 1.0 || std::floor(n_value) != n_value ||
            n_value > 200000000.0 || !(x > 0.0) || !std::isfinite(x))
        mexErrMsgIdAndTxt("imported_swe_native:RadialRange",
            "N and x must be positive finite values.");
    const int N = static_cast<int>(n_value);
    const int last = N + 1;
    const bool need_j = family != "y";
    const bool need_y = family != "j";
    std::vector<scaled_number> j, y;
    const bool forward = x > static_cast<double>(last) + 20.0;
    const int extra = std::max(96,
        static_cast<int>(std::ceil(8.0*std::cbrt(std::max(1.0, x)))));
    if (need_j) {
        if (forward) upward_j(x, last, j); else miller_j(x, last, extra, j);
    }
    if (need_y) upward_y(x, last, y);

    const bool complex_output = family == "h1" || family == "h2";
    plhs[0] = mxCreateDoubleMatrix(1, N, complex_output ? mxCOMPLEX : mxREAL);
    plhs[1] = mxCreateDoubleMatrix(1, N, complex_output ? mxCOMPLEX : mxREAL);
    plhs[2] = mxCreateDoubleMatrix(1, 7, mxREAL);
    double* z_real = mxGetPr(plhs[0]);
    double* z_imag = mxGetPi(plhs[0]);
    double* z2_real = mxGetPr(plhs[1]);
    double* z2_imag = mxGetPi(plhs[1]);
    double* diagnostics = mxGetPr(plhs[2]);
    double underflow = 0.0;
    double overflow = 0.0;
    std::int64_t minimum_exponent = std::numeric_limits<std::int64_t>::max();
    std::int64_t maximum_exponent = std::numeric_limits<std::int64_t>::min();
    const double imaginary_sign = family == "h2" ? -1.0 : 1.0;
    for (int n=1; n<=N; ++n) {
        const scaled_number j2 = need_j ? multiply(subtract(
            multiply(j[static_cast<std::size_t>(n - 1)], n + 1.0),
            multiply(j[static_cast<std::size_t>(n + 1)], n)),
            1.0/(2.0*n + 1.0)) : scaled_number{0.0, 0};
        const scaled_number y2 = need_y ? multiply(subtract(
            multiply(y[static_cast<std::size_t>(n - 1)], n + 1.0),
            multiply(y[static_cast<std::size_t>(n + 1)], n)),
            1.0/(2.0*n + 1.0)) : scaled_number{0.0, 0};
        if (need_j) {
            z_real[n - 1] = to_double(j[static_cast<std::size_t>(n)],
                underflow, overflow);
            z2_real[n - 1] = to_double(j2, underflow, overflow);
        } else {
            z_real[n - 1] = to_double(y[static_cast<std::size_t>(n)],
                underflow, overflow);
            z2_real[n - 1] = to_double(y2, underflow, overflow);
        }
        if (complex_output) {
            z_imag[n - 1] = imaginary_sign*to_double(
                y[static_cast<std::size_t>(n)], underflow, overflow);
            z2_imag[n - 1] = imaginary_sign*to_double(y2, underflow, overflow);
        }
        const scaled_number main_value = need_y ?
            y[static_cast<std::size_t>(n)] : j[static_cast<std::size_t>(n)];
        if (main_value.mantissa != 0.0) {
            minimum_exponent = std::min(minimum_exponent, main_value.exponent2);
            maximum_exponent = std::max(maximum_exponent, main_value.exponent2);
        }
    }
    diagnostics[0] = need_j ? residual(j, x) : 0.0;
    diagnostics[1] = need_y ? residual(y, x) : 0.0;
    diagnostics[2] = static_cast<double>(minimum_exponent);
    diagnostics[3] = static_cast<double>(maximum_exponent);
    diagnostics[4] = underflow;
    diagnostics[5] = overflow;
    diagnostics[6] = forward ? 1.0 : 2.0;
    if (overflow > 0.0)
        mexErrMsgIdAndTxt("imported_swe_native:RadialFP64Range",
            "The requested radial function exceeds the FP64 output range.");
}
