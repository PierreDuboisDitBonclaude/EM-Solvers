#pragma once
#include "swe_openmp_runtime.hpp"
#ifdef _OPENMP
#include <omp.h>
#endif
#include <qd/dd_real.h>
#include <qd/qd_real.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <exception>
#include <stdexcept>
#include <vector>

namespace drd_swe_field_qd {
template <class R> struct Ops;

template <> struct Ops<double> {
  static double pi() { return std::acos(-1.0); }
  static double value(double a) { return a; }
  static int bits() { return 53; }
  static double scale2(double a, long long exponent) {
    return std::ldexp(a, static_cast<int>(exponent));
  }
};

template <> struct Ops<dd_real> {
  static dd_real pi() { return dd_real::_pi; }
  static double value(const dd_real &a) { return to_double(a); }
  static int bits() { return 106; }
  static dd_real scale2(const dd_real &a, long long exponent) {
    return a * std::ldexp(1.0, static_cast<int>(exponent));
  }
};

template <> struct Ops<qd_real> {
  static qd_real pi() { return qd_real::_pi; }
  static double value(const qd_real &a) { return to_double(a); }
  static int bits() { return 212; }
  static qd_real scale2(const qd_real &a, long long exponent) {
    return a * std::ldexp(1.0, static_cast<int>(exponent));
  }
};

template <class R> struct LimbInput;

template <> struct LimbInput<double> {
  static int count() { return 1; }
};

template <> struct LimbInput<dd_real> {
  static int count() { return 2; }
};

template <> struct LimbInput<qd_real> {
  static int count() { return 4; }
};

template <class R> struct Complex {
  R real;
  R imag;
};

template <class R> struct Scaled {
  R mantissa;
  long long exponent;

  Scaled() : mantissa(0), exponent(0) {}
  explicit Scaled(const R &value) : mantissa(value), exponent(0) {
    normalize();
  }
  Scaled(const R &value, long long exponent_value)
      : mantissa(value), exponent(exponent_value) {
    normalize();
  }
  bool zero() const { return mantissa == R(0); }
  void normalize() {
    const double magnitude = std::abs(Ops<R>::value(mantissa));
    if (magnitude == 0.0) {
      exponent = 0;
      return;
    }
    int shift = 0;
    std::frexp(magnitude, &shift);
    mantissa = Ops<R>::scale2(mantissa, -shift);
    exponent += shift;
  }
};

template <class R> Scaled<R> add(Scaled<R> a, Scaled<R> b) {
  if (a.zero())
    return b;
  if (b.zero())
    return a;
  if (a.exponent < b.exponent)
    std::swap(a, b);
  const long long difference = a.exponent - b.exponent;
  if (difference > Ops<R>::bits() + 4)
    return a;
  return Scaled<R>(a.mantissa + Ops<R>::scale2(b.mantissa, -difference),
                   a.exponent);
}

template <class R> Scaled<R> negate(Scaled<R> value) {
  value.mantissa = -value.mantissa;
  return value;
}

template <class R> Scaled<R> subtract(Scaled<R> a, Scaled<R> b) {
  return add(a, negate(b));
}

template <class R> Scaled<R> multiply(const Scaled<R> &a, const Scaled<R> &b) {
  if (a.zero() || b.zero())
    return Scaled<R>();
  return Scaled<R>(a.mantissa * b.mantissa, a.exponent + b.exponent);
}

template <class R> Scaled<R> multiply(const Scaled<R> &a, const R &b) {
  if (a.zero() || b == R(0))
    return Scaled<R>();
  return Scaled<R>(a.mantissa * b, a.exponent);
}

template <class R> Scaled<R> divide(const Scaled<R> &a, const Scaled<R> &b) {
  return Scaled<R>(a.mantissa / b.mantissa, a.exponent - b.exponent);
}

template <class R> Scaled<R> divide(const Scaled<R> &a, const R &b) {
  return Scaled<R>(a.mantissa / b, a.exponent);
}

template <class R> struct ScaledComplex {
  Scaled<R> real;
  Scaled<R> imag;
};

template <class R> ScaledComplex<R> make_complex(const Complex<R> &value) {
  return {Scaled<R>(value.real), Scaled<R>(value.imag)};
}

template <class R>
ScaledComplex<R> coefficient(std::size_t index, std::size_t value_count,
                             const double *q_real, const double *q_imag,
                             const double *real_limbs,
                             const std::int64_t *real_exponents,
                             const double *imag_limbs,
                             const std::int64_t *imag_exponents) {
  if (real_limbs != nullptr && real_exponents != nullptr &&
      imag_limbs != nullptr && imag_exponents != nullptr) {
    ScaledComplex<R> result;
    for (int limb = 0; limb < LimbInput<R>::count(); ++limb) {
      const std::size_t component_index =
          index + value_count * static_cast<std::size_t>(limb);
      result.real = add(
          result.real,
          Scaled<R>(R(real_limbs[component_index]),
                    static_cast<long long>(real_exponents[component_index])));
      result.imag = add(
          result.imag,
          Scaled<R>(R(imag_limbs[component_index]),
                    static_cast<long long>(imag_exponents[component_index])));
    }
    return result;
  }
  return make_complex(Complex<R>{R(q_real[index]),
                                  R(q_imag ? q_imag[index] : 0.0)});
}

template <class R>
ScaledComplex<R> add(ScaledComplex<R> a, ScaledComplex<R> b) {
  return {add(a.real, b.real), add(a.imag, b.imag)};
}

template <class R> ScaledComplex<R> negate(ScaledComplex<R> value) {
  return {negate(value.real), negate(value.imag)};
}

template <class R>
ScaledComplex<R> multiply(const ScaledComplex<R> &a, const Scaled<R> &b) {
  return {multiply(a.real, b), multiply(a.imag, b)};
}

template <class R>
ScaledComplex<R> multiply(const ScaledComplex<R> &a, const R &b) {
  return {multiply(a.real, b), multiply(a.imag, b)};
}

template <class R>
ScaledComplex<R> multiply(const ScaledComplex<R> &a, const Complex<R> &b) {
  return {subtract(multiply(a.real, b.real), multiply(a.imag, b.imag)),
          add(multiply(a.real, b.imag), multiply(a.imag, b.real))};
}

template <class R>
ScaledComplex<R> multiply(const ScaledComplex<R> &a,
                          const ScaledComplex<R> &b) {
  return {subtract(multiply(a.real, b.real), multiply(a.imag, b.imag)),
          add(multiply(a.real, b.imag), multiply(a.imag, b.real))};
}

template <class R>
ScaledComplex<R> divide(const ScaledComplex<R> &a, const R &b) {
  return {divide(a.real, b), divide(a.imag, b)};
}

template <class R> Complex<R> complex_multiply(Complex<R> a, Complex<R> b) {
  return {a.real * b.real - a.imag * b.imag, a.real * b.imag + a.imag * b.real};
}

template <class R> double output_value(const Scaled<R> &value) {
  if (value.zero())
    return 0.0;
  if (value.exponent > std::numeric_limits<int>::max())
    return std::copysign(std::numeric_limits<double>::infinity(),
                         Ops<R>::value(value.mantissa));
  if (value.exponent < std::numeric_limits<int>::min())
    return std::copysign(0.0, Ops<R>::value(value.mantissa));
  return std::ldexp(Ops<R>::value(value.mantissa),
                    static_cast<int>(value.exponent));
}

template <class R>
void store_scaled_value(const Scaled<R> &value, std::size_t index,
                        std::size_t value_count, double *components,
                        std::int64_t *exponent) {
  if (components == nullptr || exponent == nullptr)
    return;
  R residual = value.mantissa;
  for (int component = 0; component < LimbInput<R>::count(); ++component) {
    const double part = Ops<R>::value(residual);
    components[index + value_count * static_cast<std::size_t>(component)] =
        part;
    residual = residual - R(part);
  }
  exponent[index] = static_cast<std::int64_t>(value.exponent);
}

template <class R> Complex<R> phase_minus_i(int power) {
  switch ((power % 4 + 4) % 4) {
  case 0:
    return {R(1), R(0)};
  case 1:
    return {R(0), R(-1)};
  case 2:
    return {R(-1), R(0)};
  default:
    return {R(0), R(1)};
  }
}

template <class R>
void radial_functions(int order_count, const R &argument, bool farfield,
                      std::vector<ScaledComplex<R>> &radial,
                      std::vector<ScaledComplex<R>> &radial_two) {
  radial.resize(static_cast<std::size_t>(order_count));
  radial_two.resize(static_cast<std::size_t>(order_count));
  if (farfield) {
    const R scale = sqrt(R(4) * Ops<R>::pi());
    for (int n = 1; n <= order_count; ++n) {
      radial[static_cast<std::size_t>(n - 1)] =
          make_complex(phase_minus_i<R>(n + 1));
      radial_two[static_cast<std::size_t>(n - 1)] =
          make_complex(phase_minus_i<R>(n));
      radial[static_cast<std::size_t>(n - 1)] =
          multiply(radial[static_cast<std::size_t>(n - 1)], scale);
      radial_two[static_cast<std::size_t>(n - 1)] =
          multiply(radial_two[static_cast<std::size_t>(n - 1)], scale);
    }
    return;
  }

  const int highest = order_count + 1;
  std::vector<Scaled<R>> j(static_cast<std::size_t>(highest + 1));
  std::vector<Scaled<R>> y(static_cast<std::size_t>(highest + 1));
  const R sine = sin(argument);
  const R cosine = cos(argument);
  j[0] = Scaled<R>(sine / argument);
  y[0] = Scaled<R>(-cosine / argument);
  j[1] = Scaled<R>(sine / (argument * argument) - cosine / argument);
  y[1] = Scaled<R>(-cosine / (argument * argument) - sine / argument);

  if (Ops<R>::value(argument) > static_cast<double>(order_count) + 20.0) {
    for (int n = 1; n < highest; ++n)
      j[static_cast<std::size_t>(n + 1)] = subtract(
          multiply(j[static_cast<std::size_t>(n)], R(2 * n + 1) / argument),
          j[static_cast<std::size_t>(n - 1)]);
  } else {
    const int limit = std::max(
        highest + 32,
        highest + static_cast<int>(1.5 * std::sqrt(order_count + 1.0) + 16));
    std::vector<Scaled<R>> work(static_cast<std::size_t>(limit + 2));
    work[static_cast<std::size_t>(limit)] = Scaled<R>(R(1));
    for (int n = limit; n >= 1; --n)
      work[static_cast<std::size_t>(n - 1)] = subtract(
          multiply(work[static_cast<std::size_t>(n)], R(2 * n + 1) / argument),
          work[static_cast<std::size_t>(n + 1)]);
    const Scaled<R> normalization = divide(j[0], work[0]);
    for (int n = 0; n <= highest; ++n)
      j[static_cast<std::size_t>(n)] =
          multiply(work[static_cast<std::size_t>(n)], normalization);
  }
  for (int n = 1; n < highest; ++n)
    y[static_cast<std::size_t>(n + 1)] = subtract(
        multiply(y[static_cast<std::size_t>(n)], R(2 * n + 1) / argument),
        y[static_cast<std::size_t>(n - 1)]);

  for (int n = 1; n <= order_count; ++n) {
    const ScaledComplex<R> lower{j[static_cast<std::size_t>(n - 1)],
                                 y[static_cast<std::size_t>(n - 1)]};
    const ScaledComplex<R> current{j[static_cast<std::size_t>(n)],
                                   y[static_cast<std::size_t>(n)]};
    const ScaledComplex<R> upper{j[static_cast<std::size_t>(n + 1)],
                                 y[static_cast<std::size_t>(n + 1)]};
    radial[static_cast<std::size_t>(n - 1)] = current;
    radial_two[static_cast<std::size_t>(n - 1)] =
        divide(add(multiply(lower, R(n + 1)), negate(multiply(upper, R(n)))),
               R(2 * n + 1));
  }
}

template <class R>
void add_mode(ScaledComplex<R> total[6], int n, int m, int row, int mode_count,
              int order_count,
              const Scaled<R> &p, const Scaled<R> &d, const Scaled<R> &v,
              const R &argument, const Complex<R> &phase,
              const double *q_real, const double *q_imag,
              const double *q_real_limbs,
              const std::int64_t *q_real_exponents,
              const double *q_imag_limbs,
              const std::int64_t *q_imag_exponents,
              const std::vector<ScaledComplex<R>> &radial,
              const std::vector<ScaledComplex<R>> &radial_two, bool farfield) {
  const std::size_t mode = row + static_cast<std::size_t>(mode_count) * (n - 1);
  const std::size_t q_index = 2 * mode;
  const std::size_t value_count =
      static_cast<std::size_t>(2) * mode_count * order_count;
  const ScaledComplex<R> q1 = coefficient<R>(
      q_index, value_count, q_real, q_imag, q_real_limbs, q_real_exponents,
      q_imag_limbs, q_imag_exponents);
  const ScaledComplex<R> q2 = coefficient<R>(
      q_index + 1, value_count, q_real, q_imag, q_real_limbs,
      q_real_exponents, q_imag_limbs, q_imag_exponents);
  if (q1.real.zero() && q1.imag.zero() && q2.real.zero() && q2.imag.zero())
    return;
  const Complex<R> iv{R(0), R(m)};
  const ScaledComplex<R> p_phase = multiply(make_complex(phase), p);
  const ScaledComplex<R> d_phase = multiply(make_complex(phase), d);
  const ScaledComplex<R> v_phase =
      multiply(multiply(make_complex(phase), v), iv);
  const ScaledComplex<R> r1 = radial[static_cast<std::size_t>(n - 1)];
  const ScaledComplex<R> r2 = radial_two[static_cast<std::size_t>(n - 1)];
  R alpha = R(1) / sqrt(R(2) * Ops<R>::pi() * R(n) * R(n + 1));
  if (m > 0 && (m & 1))
    alpha = -alpha;
  if (!farfield) {
    const R beta = (R(n) * R(n + 1)) / argument;
    total[0] = add(total[0],
                   multiply(multiply(multiply(r1, p_phase), q2), alpha * beta));
    total[3] = add(total[3],
                   multiply(multiply(multiply(r1, p_phase), q1), alpha * beta));
  }
  const ScaledComplex<R> e_theta = add(multiply(multiply(r1, v_phase), q1),
                                       multiply(multiply(r2, d_phase), q2));
  const ScaledComplex<R> e_phi =
      add(negate(multiply(multiply(r1, d_phase), q1)),
          multiply(multiply(r2, v_phase), q2));
  const ScaledComplex<R> h_theta = add(multiply(multiply(r1, v_phase), q2),
                                       multiply(multiply(r2, d_phase), q1));
  const ScaledComplex<R> h_phi =
      add(negate(multiply(multiply(r1, d_phase), q2)),
          multiply(multiply(r2, v_phase), q1));
  total[1] = add(total[1], multiply(e_theta, alpha));
  total[2] = add(total[2], multiply(e_phi, alpha));
  total[4] = add(total[4], multiply(h_theta, alpha));
  total[5] = add(total[5], multiply(h_phi, alpha));
}

template <class R>
void generated_direction_core(double seed,int ts,int p,R world[3]) {
  R z(seed);
  for (int iteration=0;iteration<20;++iteration) {
    R previous(1),pn=z;
    for(int n=2;n<=ts;++n) {
      const R next=(R(2*n-1)*z*pn-R(n-1)*previous)/R(n);
      previous=pn;pn=next;
    }
    const R derivative=R(ts)*(z*pn-previous)/(z*z-R(1));
    const R next=z-pn/derivative;
    if(next==z) break;
    z=next;
  }
  const R st=sqrt(R(1)-z*z),angle=R(2*p)*Ops<R>::pi()/R(2*ts-1);
  world[0]=st*cos(angle);world[1]=st*sin(angle);world[2]=z;
}

template <class R>
Scaled<R> geometry_input(const double *buffer,std::size_t point,std::size_t count,
                 int column,int packed) {
  if(packed!=2) return Scaled<R>(R(buffer[point+count*column]));
  const int limbs=static_cast<int>(buffer[point+39*count]);
  Scaled<R> value;
  const std::size_t stride=count*40, index=point+count*column;
  for(int l=0;l<limbs;++l)
    value=add(value,Scaled<R>(R(buffer[index+stride*(1+l)]),
        static_cast<long long>(buffer[index+stride*(1+limbs+l)])));
  return value;
}
template <class R> Scaled<R> scaled_sqrt(Scaled<R> value) {
  if(value.exponent%2!=0) { value.mantissa=value.mantissa*R(2); --value.exponent; }
  return Scaled<R>(sqrt(value.mantissa),value.exponent/2);
}
template <class R> R real_argument(const Scaled<R> &value) {
  const R result=Ops<R>::scale2(value.mantissa,value.exponent);
  if(!std::isfinite(Ops<R>::value(result)) || (!value.zero() && result==R(0)))
    throw std::runtime_error("A dimensionless physical argument exceeds the selected real range.");
  return result;
}

template <class R>
void evaluate_point(int order_count, int point, const double *radius,
                    const double *theta, const double *phi, double wave_number,
                    double eta_admit, const double *alpha, const double *q_real,
                    const double *q_imag, const double *q_real_limbs,
                    const std::int64_t *q_real_exponents,
                    const double *q_imag_limbs,
                    const std::int64_t *q_imag_exponents, bool farfield,
                    double *e_real,
                    double *e_imag, double *h_real, double *h_imag,
                    std::size_t point_count, double *e_real_mantissa,
                    std::int64_t *e_real_exponent,
                    double *e_imag_mantissa,
                    std::int64_t *e_imag_exponent,
                    double *h_real_mantissa,
                    std::int64_t *h_real_exponent,
                    double *h_imag_mantissa,
                    std::int64_t *h_imag_exponent, int packed_geometry) {
  const int mode_count = 2 * order_count + 1;
  const auto input = [&](int column) { return geometry_input<R>(radius,point,point_count,column,packed_geometry); };
  Scaled<R> k{R(wave_number)},eta{R(eta_admit)};
  if (packed_geometry && radius[point + 21*point_count] > 0.0) {
    k=multiply(divide(input(20),input(21)),R(2)*Ops<R>::pi());
    eta=scaled_sqrt(divide(input(22),input(23)));
  }
  if(packed_geometry==2) {
    const int kmode=static_cast<int>(radius[point+26*point_count]);
    const int emode=static_cast<int>(radius[point+27*point_count]);
    if(kmode==1) k=input(24);
    if(kmode==2) k=divide(Scaled<R>(R(2)*Ops<R>::pi()),input(29));
    if(emode==1) eta=input(25);
    if(emode==2) eta=divide(Scaled<R>(R(1)),input(28));
  }
  Scaled<R> r=input(0);
  R sine(0),cosine(1),cp(1),sp(0);
  if(!packed_geometry || radius[point+19*point_count]==0.0) {
    const R theta_value(theta[point]),phi_value(phi[point]);
    sine=sin(theta_value);cosine=cos(theta_value);cp=cos(phi_value);sp=sin(phi_value);
  }
  if(packed_geometry && radius[point+19*point_count]!=0.0) {
    Scaled<R> local[3],world[3]={input(1),input(2),input(3)};
    const bool direction=radius[point+19*point_count]>=2.0;
    if(radius[point+19*point_count]==3.0) {
      R generated[3];
      generated_direction_core(radius[point+3*point_count],int(radius[point+2*point_count]),int(radius[point+point_count]),generated);
      for(int j=0;j<3;++j) world[j]=Scaled<R>(generated[j]);
    }
    for(int c=0;c<3;++c) {
      for(int j=0;j<3;++j) {
        Scaled<R> v=world[j];
        if(!direction) v=subtract(v,input(packed_geometry==2 && radius[point+30*point_count]!=0 ? 16+j : 13+j));
        local[c]=add(local[c],multiply(v,input(4+j+3*c)));
      }
      if(!direction && !(packed_geometry==2 && radius[point+30*point_count]!=0))
        local[c]=subtract(local[c],input(16+c));
    }
    const Scaled<R> xy=scaled_sqrt(add(multiply(local[0],local[0]),multiply(local[1],local[1])));
    r=scaled_sqrt(add(multiply(xy,xy),multiply(local[2],local[2])));
    if(r.zero()) throw std::runtime_error("A target coincides with the expansion center.");
    if(!direction && packed_geometry==2 && Ops<R>::value(subtract(r,input(31)).mantissa)<0)
      throw std::runtime_error("A target lies inside the outgoing-SWE validity sphere.");
    sine=real_argument(divide(xy,r)); cosine=real_argument(divide(local[2],r));
    cp=xy.zero() ? R(1) : real_argument(divide(local[0],xy));
    sp=xy.zero() ? R(0) : real_argument(divide(local[1],xy));
  }
  const R argument=farfield ? R(1) : real_argument(multiply(k,r));
  std::vector<ScaledComplex<R>> radial, radial_two;
  radial_functions(order_count, argument, farfield, radial, radial_two);
  ScaledComplex<R> total[6];
  Scaled<R> diagonal_p(R(1) / sqrt(R(2))), diagonal_d;

  for (int absolute_m = 0; absolute_m <= order_count; ++absolute_m) {
    Scaled<R> previous_p = diagonal_p;
    Scaled<R> previous_d = diagonal_d;
    std::vector<Scaled<R>> p_values(static_cast<std::size_t>(order_count + 1));
    std::vector<Scaled<R>> d_values(static_cast<std::size_t>(order_count + 1));
    if (absolute_m >= 1) {
      p_values[static_cast<std::size_t>(absolute_m)] = previous_p;
      d_values[static_cast<std::size_t>(absolute_m)] = previous_d;
    }
    if (absolute_m < order_count) {
      const R factor = sqrt(R(2 * absolute_m + 3));
      Scaled<R> current_p = multiply(previous_p, factor * cosine);
      Scaled<R> current_d = multiply(
          add(multiply(previous_p, -sine), multiply(previous_d, cosine)),
          factor);
      p_values[static_cast<std::size_t>(absolute_m + 1)] = current_p;
      d_values[static_cast<std::size_t>(absolute_m + 1)] = current_d;
      for (int n = absolute_m + 2; n <= order_count; ++n) {
        const R nn(n), mm(absolute_m);
        const R a = sqrt((R(4) * nn * nn - R(1)) / (nn * nn - mm * mm));
        const R b =
            sqrt((R(2) * nn + R(1)) * ((nn - R(1)) * (nn - R(1)) - mm * mm) /
                 ((R(2) * nn - R(3)) * (nn * nn - mm * mm)));
        const Scaled<R> next_p =
            subtract(multiply(current_p, a * cosine), multiply(previous_p, b));
        const Scaled<R> next_d =
            subtract(multiply(add(multiply(current_p, -sine),
                                  multiply(current_d, cosine)),
                              a),
                     multiply(previous_d, b));
        previous_p = current_p;
        previous_d = current_d;
        current_p = next_p;
        current_d = next_d;
        p_values[static_cast<std::size_t>(n)] = current_p;
        d_values[static_cast<std::size_t>(n)] = current_d;
      }
    }
    const int sign_count = absolute_m == 0 ? 1 : 2;
    for (int sign_index = 0; sign_index < sign_count; ++sign_index) {
      const int m = sign_index == 0 ? absolute_m : -absolute_m;
      const int row = m + order_count;
      Complex<R> phase{R(1),R(0)}, base{cp,m < 0 ? -sp : sp};
      int power = std::abs(m);
      while (power > 0) {
        if (power & 1) phase = complex_multiply(phase,base);
        base = complex_multiply(base,base); power >>= 1;
      }
      for (int n = std::max(1, absolute_m); n <= order_count; ++n) {
        const Scaled<R> p = p_values[static_cast<std::size_t>(n)];
        const Scaled<R> d = d_values[static_cast<std::size_t>(n)];
        Scaled<R> v;
        if (std::abs(Ops<R>::value(sine)) > 1e-12)
          v = divide(p, sine);
        else if (absolute_m == 1)
          v = multiply(d, Ops<R>::value(cosine) >= 0.0 ? R(1) : R(-1));
        add_mode(total, n, m, row, mode_count, order_count, p, d, v, argument,
                 phase, q_real, q_imag,
                 q_real_limbs, q_real_exponents, q_imag_limbs,
                 q_imag_exponents, radial, radial_two, farfield);
      }
    }
    if (absolute_m < order_count) {
      const int next_m = absolute_m + 1;
      const R factor = sqrt(R(2 * next_m + 1) / R(2 * next_m));
      const Scaled<R> next_p = multiply(diagonal_p, factor * sine);
      const Scaled<R> next_d = multiply(
          add(multiply(diagonal_p, cosine), multiply(diagonal_d, sine)),
          factor);
      diagonal_p = next_p;
      diagonal_d = next_d;
    }
  }

  const Scaled<R> electric_scale=divide(k,scaled_sqrt(eta));
  const ScaledComplex<R> magnetic_scale{Scaled<R>(),negate(multiply(k,scaled_sqrt(eta)))};
  for (int component = 0; component < 3; ++component) {
    total[component] = multiply(total[component], electric_scale);
    total[component + 3] = multiply(total[component + 3], magnetic_scale);
  }
  ScaledComplex<R> electric[3], magnetic[3];
  electric[0] =
      add(add(multiply(total[0], sine * cp), multiply(total[1], cosine * cp)),
          multiply(total[2], -sp));
  electric[1] =
      add(add(multiply(total[0], sine * sp), multiply(total[1], cosine * sp)),
          multiply(total[2], cp));
  electric[2] = add(multiply(total[0], cosine), multiply(total[1], -sine));
  magnetic[0] =
      add(add(multiply(total[3], sine * cp), multiply(total[4], cosine * cp)),
          multiply(total[5], -sp));
  magnetic[1] =
      add(add(multiply(total[3], sine * sp), multiply(total[4], cosine * sp)),
          multiply(total[5], cp));
  magnetic[2] = add(multiply(total[3], cosine), multiply(total[4], -sine));
  for (int component = 0; component < 3; ++component) {
    const std::size_t output =
        static_cast<std::size_t>(point) +
        point_count * static_cast<std::size_t>(component);
    e_real[output] = output_value(electric[component].real);
    e_imag[output] = output_value(electric[component].imag);
    h_real[output] = output_value(magnetic[component].real);
    h_imag[output] = output_value(magnetic[component].imag);
    const std::size_t output_value_count = point_count * 3;
    store_scaled_value(electric[component].real, output, output_value_count,
                       e_real_mantissa, e_real_exponent);
    store_scaled_value(electric[component].imag, output, output_value_count,
                       e_imag_mantissa, e_imag_exponent);
    store_scaled_value(magnetic[component].real, output, output_value_count,
                       h_real_mantissa, h_real_exponent);
    store_scaled_value(magnetic[component].imag, output, output_value_count,
                       h_imag_mantissa, h_imag_exponent);
  }
}

template <class R>
void solve(int order_count, const double *q_real, const double *q_imag,
           const double *q_real_limbs,
           const std::int64_t *q_real_exponents,
           const double *q_imag_limbs,
           const std::int64_t *q_imag_exponents,
           const double *radius, const double *theta, const double *phi,
           std::size_t point_count, double wave_number, double eta_admit,
           const double *alpha, bool farfield, double *e_real, double *e_imag,
           double *h_real, double *h_imag, bool parallel = true,
           double *e_real_mantissa = nullptr,
           std::int64_t *e_real_exponent = nullptr,
           double *e_imag_mantissa = nullptr,
           std::int64_t *e_imag_exponent = nullptr,
           double *h_real_mantissa = nullptr,
           std::int64_t *h_real_exponent = nullptr,
           double *h_imag_mantissa = nullptr,
           std::int64_t *h_imag_exponent = nullptr, int packed_geometry = false,
           int *threads_used = nullptr) {
  drd_swe_runtime::retain_openmp();
  std::exception_ptr failure;
  const int requested=packed_geometry==2?static_cast<int>(radius[32*point_count]):0;
  int workers=1;
#ifdef _OPENMP
  workers=parallel?(requested>0?requested:omp_get_max_threads()):1;
#else
  if(requested>1) throw std::runtime_error("This field backend was built without OpenMP.");
#endif
  std::vector<int> used(workers,0);
#pragma omp parallel for schedule(dynamic, 1) num_threads(workers)
  for (std::ptrdiff_t point = 0;
       point < static_cast<std::ptrdiff_t>(point_count); ++point) {
#ifdef _OPENMP
    used[omp_get_thread_num()]=1;
#else
    used[0]=1;
#endif
    try {
    evaluate_point<R>(order_count, static_cast<int>(point), radius, theta, phi,
                      wave_number, eta_admit, alpha, q_real, q_imag,
                      q_real_limbs, q_real_exponents, q_imag_limbs,
                      q_imag_exponents, farfield, e_real, e_imag, h_real,
                      h_imag, point_count, e_real_mantissa, e_real_exponent,
                      e_imag_mantissa, e_imag_exponent, h_real_mantissa,
                      h_real_exponent, h_imag_mantissa, h_imag_exponent, packed_geometry);
    } catch(...) {
#pragma omp critical(swe_field_error)
      { if(!failure) failure=std::current_exception(); }
    }
  }
  if(failure) std::rethrow_exception(failure);
  if(threads_used) *threads_used=static_cast<int>(std::count(used.begin(),used.end(),1));
}
} // namespace drd_swe_field_qd
