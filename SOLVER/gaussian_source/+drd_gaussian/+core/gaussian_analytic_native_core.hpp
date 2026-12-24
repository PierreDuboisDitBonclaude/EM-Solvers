#pragma once
#include <cmath>
#include <cstddef>
#include <type_traits>
#ifndef __CUDACC__
#include "gaussian_openmp_runtime.hpp"
#endif
#ifndef GAUSSIAN_PHYSICS_FUNCTION
#define GAUSSIAN_PHYSICS_FUNCTION
#endif
namespace drd_gaussian_analytic {
template <class R> struct C {
  R r;
  R i;
};
template <class R> GAUSSIAN_PHYSICS_FUNCTION C<R> add(C<R> a, C<R> b) { return {a.r + b.r, a.i + b.i}; }
template <class R> GAUSSIAN_PHYSICS_FUNCTION C<R> sub(C<R> a, C<R> b) { return {a.r - b.r, a.i - b.i}; }
template <class R> GAUSSIAN_PHYSICS_FUNCTION C<R> mul(C<R> a, C<R> b) {
  return {a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r};
}
template <class R> GAUSSIAN_PHYSICS_FUNCTION C<R> scale(C<R> a, R b) { return {a.r * b, a.i * b}; }
template <class R> GAUSSIAN_PHYSICS_FUNCTION C<R> div(C<R> a, C<R> b) {
  R d = b.r * b.r + b.i * b.i;
  return {(a.r * b.r + a.i * b.i) / d, (a.i * b.r - a.r * b.i) / d};
}
template <class R> GAUSSIAN_PHYSICS_FUNCTION C<R> cexp(C<R> a) {
  R e = exp(a.r);
  return {e * cos(a.i), e * sin(a.i)};
}
template <class R> GAUSSIAN_PHYSICS_FUNCTION C<R> csqrt(C<R> a) {
  R m = sqrt(a.r * a.r + a.i * a.i);
  if(!std::is_same<R,double>::value) {
    if(m==R(0)) return {R(0),R(0)};
    const bool negative=a.r<R(0);
    const R major=sqrt((m+(negative?-a.r:a.r))/R(2));
    const R minor=a.i/(R(2)*major);
    if(!negative) return {major,minor};
    return {a.i<R(0)?-minor:minor,a.i<R(0)?-major:major};
  }
  R u = sqrt((m + a.r) / R(2));
  R v = sqrt((m - a.r) / R(2));
  if (a.i < R(0))
    v = -v;
  return {u, v};
}
template <class R> GAUSSIAN_PHYSICS_FUNCTION double value(R a);
template <class R> GAUSSIAN_PHYSICS_FUNCTION R pi_value();
template<class R> struct Inputs {
  const R *xyz=nullptr,*position=nullptr,*rotation=nullptr,*normal=nullptr;
  R taper,angle,k,eta,power;
  bool default_power=false;
  C<R>* fields=nullptr;
  R *normalization_value=nullptr,*power_value=nullptr;
};
template<class R> GAUSSIAN_PHYSICS_FUNCTION inline R input_value(const R* precise,const double* ordinary,std::size_t i) {
  return precise?precise[i]:R(ordinary[i]);
}
template <class R>
GAUSSIAN_PHYSICS_FUNCTION void precision_components(R a, double *output, int component_count) {
  if (component_count <= 0 || output == nullptr)
    return;
  output[0] = value(a);
  for (int component = 1; component < component_count; ++component)
    output[component] = 0.0;
}
template <class R> GAUSSIAN_PHYSICS_FUNCTION R gaussian_power_integral(R a) {
  if (std::abs(value(a)) < 0.5) {
    R result(0);
    R power_over_factorial(1);
    for (int order = 0; order <= 4096; ++order) {
      R moment(0);
      if (order % 2 == 0) {
        moment += R(2) / R(order + 1);
        moment += R(2) / R(order + 3);
      } else {
        moment += R(4) / R(order + 2);
      }
      const R next=result+power_over_factorial*moment;
      if(order>4 && next==result) break;
      result=next;
      power_over_factorial = power_over_factorial * a / R(order + 1);
    }
    return result;
  }
  const R inverse = R(1) / a;
  const R inverse2 = inverse * inverse;
  const R inverse3 = inverse2 * inverse;
  return exp(a) *
             (R(4) * inverse - R(4) * inverse2 + R(2) * inverse3) -
         R(2) * exp(-a) * inverse3;
}
template <class R> GAUSSIAN_PHYSICS_FUNCTION void cross(C<R> *out, const C<R> *a, const C<R> *b) {
  out[0] = sub(mul(a[1], b[2]), mul(a[2], b[1]));
  out[1] = sub(mul(a[2], b[0]), mul(a[0], b[2]));
  out[2] = sub(mul(a[0], b[1]), mul(a[1], b[0]));
}
template <class R> GAUSSIAN_PHYSICS_FUNCTION void cross_real(C<R> *out, const C<R> *a, const R *b) {
  C<R> bc[3] = {{b[0], R(0)}, {b[1], R(0)}, {b[2], R(0)}};
  cross(out, a, bc);
}
template <class R>
GAUSSIAN_PHYSICS_FUNCTION void csp_pair(const C<R> *rv, C<R> radius, C<R> q1, C<R> q2, const R *ue,
              const R *um, R eta, C<R> *e, C<R> *h) {
  C<R> uec[3] = {{ue[0], R(0)}, {ue[1], R(0)}, {ue[2], R(0)}},
       umc[3] = {{um[0], R(0)}, {um[1], R(0)}, {um[2], R(0)}};
  C<R> dot_e{R(0), R(0)}, dot_m{R(0), R(0)};
  for (int c = 0; c < 3; ++c) {
    dot_e = add(dot_e, scale(rv[c], ue[c]));
    dot_m = add(dot_m, scale(rv[c], um[c]));
  }
  C<R> rxue[3], rxum[3], tr_e[3], tr_m[3];
  cross(rxue, rv, uec);
  cross(rxum, rv, umc);
  cross(tr_e, rxue, rv);
  cross(tr_m, rxum, rv);
  C<R> r2 = mul(radius, radius), one{R(1), R(0)};
  for (int c = 0; c < 3; ++c) {
    C<R> erad = mul(scale(rv[c], R(2)), mul(q1, dot_e));
    C<R> etr = mul(tr_e[c], sub(one, q1));
    C<R> emag = mul(div(rxum[c], radius), q2);
    e[c] = sub(div(add(erad, etr), r2), emag);
    C<R> hrad = mul(scale(rv[c], R(2)), mul(q1, dot_m));
    C<R> htr = mul(tr_m[c], sub(one, q1));
    C<R> helec = mul(div(rxue[c], radius), q2);
    h[c] = scale(add(helec, div(add(hrad, htr), r2)), R(1) / eta);
  }
}
template <class R>
GAUSSIAN_PHYSICS_FUNCTION void solve(const double *xyz, std::size_t n, const double *position,
           const double *rotation, double taper_db, double angle_deg,
           int polarization, bool far_field, double kd, double etad,
           double powerd, const double *nodes, const double *weights,
           std::size_t nq, const double *normal, bool current, double *er,
           double *ei, double *hr, double *hi, double *jr, double *ji,
           double *norm_out, double *power_out,
           double *er_components = nullptr, double *ei_components = nullptr,
           double *hr_components = nullptr, double *hi_components = nullptr,
           double *jr_components = nullptr, double *ji_components = nullptr,
           double *norm_components = nullptr,
           double *power_components = nullptr, int component_count = 0,
           double **transport_parts = nullptr, double **transport_exponents = nullptr,
           int transport_count = 0,
           void (*transport_store)(R,double *,double *,std::size_t,std::size_t,int) = nullptr,
           const Inputs<R>* precise=nullptr) {
  const R pi = pi_value<R>(), k=precise?precise->k:R(kd), eta=precise?precise->eta:R(etad),
          power=precise?(precise->default_power?R(4)*pi:precise->power):R(powerd),
          angle = (precise?precise->angle:R(angle_deg)) * pi / R(180), cost = cos(angle);
  const R b = (R(20) * log((R(1) + cost) / R(2)) / log(R(10)) - (precise?precise->taper:R(taper_db))) /
              (R(20) * k * (R(1) - cost) / log(R(10)));
  R sum(0);
  if (std::is_same<R, double>::value) {
    for (std::size_t q = 0; q < nq; ++q) {
      R mu(nodes[q]);
      sum += R(weights[q]) * exp(R(2) * k * b * mu) *
             (R(1) + mu) * (R(1) + mu);
    }
  } else {
    const R a = R(2) * k * b;
    sum = gaussian_power_integral(a);
  }
  R unnormalized = pi / (eta * k * k) * sum, norm = sqrt(power / unnormalized);
  if(precise && precise->normalization_value) *precise->normalization_value=norm;
  if(precise && precise->power_value) *precise->power_value=unnormalized;
  *norm_out = value(norm);
  *power_out = value(unnormalized);
  if (component_count > 0) {
    precision_components(norm, norm_components, component_count);
    precision_components(unnormalized, power_components, component_count);
  }
#ifndef __CUDACC__
  drd_gaussian_runtime::begin_call();
#endif
#pragma omp parallel for schedule(static) if (n > 128)
  for (std::ptrdiff_t p = 0; p < static_cast<std::ptrdiff_t>(n); ++p) {
#ifndef __CUDACC__
    drd_gaussian_runtime::observe_loop();
#endif
    R global[3],local[3] = {R(0), R(0), R(0)};
    for(int c=0;c<3;++c)
      global[c]=input_value(precise?precise->xyz:nullptr,xyz,p+n*c) -
                input_value(precise?precise->position:nullptr,position,c);
    for (int l = 0; l < 3; ++l)
      for (int g = 0; g < 3; ++g)
        local[l] += global[g] * input_value(precise?precise->rotation:nullptr,rotation,g+3*l);
    R rho = sqrt(local[0] * local[0] + local[1] * local[1]),
      radius = sqrt(rho * rho + local[2] * local[2]), cp(1), sp(0);
    if (rho != R(0)) {
      cp = local[0] / rho;
      sp = local[1] / rho;
    }
    R ct = local[2] / radius, st = rho / radius;
    C<R> e_local[3], h_local[3];
    if (far_field) {
      R eth[3] = {ct * cp, ct * sp, -st}, eph[3] = {-sp, cp, R(0)};
      C<R> common = scale(cexp(C<R>{R(0), -k * radius}),
                          norm / (k * radius) * exp(k * b * ct) * (R(1) + ct)),
           etheta, ephi;
      if (polarization == 1) {
        etheta = scale(common, cp);
        ephi = scale(common, -sp);
      } else if (polarization == 2) {
        etheta = scale(common, sp);
        ephi = scale(common, cp);
      } else {
        C<R> az = {cp, polarization == 3 ? -sp : sp};
        etheta = scale(mul(common, az), R(1) / sqrt(R(2)));
        if (std::is_same<R, double>::value) {
          // Preserve the historical Compat operation sequence.
          ephi = mul(etheta, C<R>{R(0), polarization == 3 ? R(-1) : R(1)});
        } else if (polarization == 3) {
          ephi = C<R>{etheta.i, -etheta.r};
        } else {
          ephi = C<R>{-etheta.i, etheta.r};
        }
      }
      for (int c = 0; c < 3; ++c) {
        e_local[c] = add(scale(etheta, eth[c]), scale(ephi, eph[c]));
        C<R> ht = scale(ephi, R(-1) / eta), hp = scale(etheta, R(1) / eta);
        h_local[c] = add(scale(ht, eth[c]), scale(hp, eph[c]));
      }
    } else {
      C<R> rv[3] = {{local[0], R(0)}, {local[1], R(0)}, {local[2], b}},
           r = csqrt(add(add(mul(rv[0], rv[0]), mul(rv[1], rv[1])),
                         mul(rv[2], rv[2]))),
           kr = scale(r, k), one{R(1), R(0)}, imag{R(0), R(1)},
           inverse = div(one, kr),
           q1 = add(mul(imag, inverse), mul(inverse, inverse)),
           q2 = sub(one, mul(imag, inverse));
      R uex[3] = {R(1), R(0), R(0)}, umx[3] = {R(0), R(1), R(0)},
        uey[3] = {R(0), R(1), R(0)}, umy[3] = {R(-1), R(0), R(0)};
      C<R> ex[3], hx[3], ey[3], hy[3];
      csp_pair(rv, r, q1, q2, uex, umx, eta, ex, hx);
      if (polarization == 1) {
        for (int c = 0; c < 3; ++c) {
          e_local[c] = ex[c];
          h_local[c] = hx[c];
        }
      } else {
        csp_pair(rv, r, q1, q2, uey, umy, eta, ey, hy);
        C<R> factor = polarization == 2
                          ? C<R>{R(1), R(0)}
                          : C<R>{R(0), polarization == 3 ? R(-1) : R(1)};
        for (int c = 0; c < 3; ++c) {
          if (polarization == 2) {
            e_local[c] = ey[c];
            h_local[c] = hy[c];
          } else {
            e_local[c] =
                scale(add(ex[c], mul(factor, ey[c])), R(1) / sqrt(R(2)));
            h_local[c] =
                scale(add(hx[c], mul(factor, hy[c])), R(1) / sqrt(R(2)));
          }
        }
      }
      C<R> scalar = scale(div(cexp(mul(C<R>{R(0), -k}, r)), kr), norm);
      for (int c = 0; c < 3; ++c) {
        e_local[c] = mul(e_local[c], scalar);
        h_local[c] = mul(h_local[c], scalar);
      }
    }
    C<R> e[3] = {{R(0), R(0)}, {R(0), R(0)}, {R(0), R(0)}},
         h[3] = {{R(0), R(0)}, {R(0), R(0)}, {R(0), R(0)}};
    for (int g = 0; g < 3; ++g)
      for (int l = 0; l < 3; ++l) {
        e[g] = add(e[g], scale(e_local[l], input_value(precise?precise->rotation:nullptr,rotation,g+3*l)));
        h[g] = add(h[g], scale(h_local[l], input_value(precise?precise->rotation:nullptr,rotation,g+3*l)));
      }
    C<R> j[3] = {{R(0), R(0)}, {R(0), R(0)}, {R(0), R(0)}};
    if (current) {
      R nv[3] = {input_value(precise?precise->normal:nullptr,normal,p),
                input_value(precise?precise->normal:nullptr,normal,p+n),
                input_value(precise?precise->normal:nullptr,normal,p+2*n)},
        nm = sqrt(nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2]);
      for (int c = 0; c < 3; ++c)
        nv[c] = nv[c] / nm;
      j[0] = scale(sub(scale(h[2], nv[1]), scale(h[1], nv[2])), R(2));
      j[1] = scale(sub(scale(h[0], nv[2]), scale(h[2], nv[0])), R(2));
      j[2] = scale(sub(scale(h[1], nv[0]), scale(h[0], nv[1])), R(2));
    }
    for (int c = 0; c < 3; ++c) {
      std::size_t i = p + n * c;
      er[i] = value(e[c].r);
      ei[i] = value(e[c].i);
      hr[i] = value(h[c].r);
      hi[i] = value(h[c].i);
      jr[i] = value(j[c].r);
      ji[i] = value(j[c].i);
      if(precise && precise->fields) {
        precise->fields[i]=e[c]; precise->fields[n*3+i]=h[c]; precise->fields[n*6+i]=j[c];
      }
      if (transport_store) {
        const R values[6]={e[c].r,e[c].i,h[c].r,h[c].i,j[c].r,j[c].i};
        for(int f=0;f<6;++f)
          transport_store(values[f],transport_parts[f],transport_exponents[f],
                          i,n*3,transport_count);
      }
      if (component_count > 0) {
        double real_parts[4] = {0.0, 0.0, 0.0, 0.0};
        double imaginary_parts[4] = {0.0, 0.0, 0.0, 0.0};
        precision_components(e[c].r, real_parts, component_count);
        precision_components(e[c].i, imaginary_parts, component_count);
        for (int part = 0; part < component_count; ++part) {
          const std::size_t offset = i + n * 3 * part;
          er_components[offset] = real_parts[part];
          ei_components[offset] = imaginary_parts[part];
        }
        precision_components(h[c].r, real_parts, component_count);
        precision_components(h[c].i, imaginary_parts, component_count);
        for (int part = 0; part < component_count; ++part) {
          const std::size_t offset = i + n * 3 * part;
          hr_components[offset] = real_parts[part];
          hi_components[offset] = imaginary_parts[part];
        }
        precision_components(j[c].r, real_parts, component_count);
        precision_components(j[c].i, imaginary_parts, component_count);
        for (int part = 0; part < component_count; ++part) {
          const std::size_t offset = i + n * 3 * part;
          jr_components[offset] = real_parts[part];
          ji_components[offset] = imaginary_parts[part];
        }
      }
    }
  }
}
} // namespace drd_gaussian_analytic
