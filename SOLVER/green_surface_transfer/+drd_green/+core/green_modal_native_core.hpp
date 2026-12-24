#pragma once

#include "green_precision_transport.hpp"
#include "green_openmp_runtime.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <exception>
#include <stdexcept>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef max
#undef max
#endif
#ifdef min
#undef min
#endif

namespace drd_green_modal {
// The MATLAB/Octave caller owns a single precision-preserving operator.
// Storage order: mode, source ring, cylindrical basis, field, target XYZ.
struct RingOperator {
  drd_green_transport::Input read;
  drd_green_transport::Output write;
  std::size_t count=0;
};

// Matrix-free ring Fourier transform, Green interaction, and reconstruction.
// Traits only supplies scalar arithmetic and binary transport, never physics.
template<class Traits> struct Core {
using Real = typename Traits::Real;
struct C { Real r; Real i; };
static C add(C a,C b) { return {a.r+b.r,a.i+b.i}; }
static C sub(C a,C b) { return {a.r-b.r,a.i-b.i}; }
static C mul(C a,C b) { return {a.r*b.r-a.i*b.i,a.r*b.i+a.i*b.r}; }
static C scale(C a,Real b) { return {a.r*b,a.i*b}; }
static C divide(C a,Real b) { return {a.r/b,a.i/b}; }
static C cis(Real a) { return {cos(a),sin(a)}; }
static C zero_complex() { return {Real(0), Real(0)}; }
static Real magnitude(Real a) { return a<Real(0) ? -a : a; }

static std::size_t vector_index(std::size_t point, int component,
                                std::size_t count) {
  return point + count * static_cast<std::size_t>(component);
}

struct Surface {
  std::size_t point_count{};
  std::size_t ring_count{};
  std::vector<int> ring;
  std::vector<std::size_t> points_per_ring;
  std::vector<std::size_t> first_index;
  std::vector<Real> global;
  std::vector<Real> local;
  std::vector<Real> phi;
  std::vector<Real> point_weight;
  std::vector<Real> ring_rho;
  std::vector<Real> ring_z;
  std::vector<Real> ring_weight;
  std::vector<std::size_t> member_start;
  std::vector<std::size_t> member;
};

struct Kernel {
  std::size_t point_count{};
  std::vector<int> ring;
  std::vector<Real> global;
  std::vector<Real> phi;
  std::vector<Real> weight;
};

static Surface describe_surface(const Real *xyz, const Real *weight,
                                const double *ring_id, std::size_t count,
                                const Real *origin, const Real *rotation,
                                double geometry_tolerance) {
  if (count == 0)
    throw std::runtime_error("Modal Ring requires nonempty surfaces.");
  Surface result;
  result.point_count = count;
  result.ring.resize(count);
  int maximum_ring = 0;
  for (std::size_t point = 0; point < count; ++point) {
    const int ring = static_cast<int>(std::llround(ring_id[point]));
    if (ring < 1 || std::fabs(ring_id[point] - ring) > 0.0)
      throw std::runtime_error("ring_id must contain positive integers.");
    result.ring[point] = ring - 1;
    maximum_ring = std::max(maximum_ring, ring);
  }
  result.ring_count = static_cast<std::size_t>(maximum_ring);
  result.points_per_ring.assign(result.ring_count, 0);
  result.first_index.assign(result.ring_count, count);
  result.global.resize(count * 3);
  result.local.resize(count * 3);
  result.phi.resize(count);
  result.point_weight.resize(count);
  result.ring_rho.resize(result.ring_count);
  result.ring_z.resize(result.ring_count);
  result.ring_weight.resize(result.ring_count);
  std::vector<Real> rho(count);
  const Real two_pi = Real(2) * Traits::pi();
  for (std::size_t point = 0; point < count; ++point) {
    for (int component = 0; component < 3; ++component) {
      const std::size_t index = vector_index(point, component, count);
      result.global[index] = Real(xyz[index]);
      Real value(0);
      for (int global_component = 0; global_component < 3;
           ++global_component) {
        const Real centered =
            Real(xyz[vector_index(point, global_component, count)]) -
            Real(origin[global_component]);
        value += centered * Real(rotation[global_component + 3 * component]);
      }
      result.local[index] = value;
    }
    const Real x = result.local[vector_index(point, 0, count)];
    const Real y = result.local[vector_index(point, 1, count)];
    rho[point] = sqrt(x * x + y * y);
    result.point_weight[point] = Real(weight[point]);
    if(!(Real(0)<result.point_weight[point]))
      throw std::runtime_error("Surface weights must be positive.");
    result.phi[point] = (x == Real(0) && y == Real(0)) ? Real(0) : atan2(y, x);
    if (result.phi[point] < Real(0))
      result.phi[point] += two_pi;
    ++result.points_per_ring[result.ring[point]];
  }
  // Stable ring membership preserves the original summation order.
  result.member_start.assign(result.ring_count + 1, 0);
  for (std::size_t ring = 0; ring < result.ring_count; ++ring)
    result.member_start[ring + 1] = result.member_start[ring] + result.points_per_ring[ring];
  result.member.resize(count);
  {
    std::vector<std::size_t> cursor(result.member_start.begin(), result.member_start.end() - 1);
    for (std::size_t point = 0; point < count; ++point)
      result.member[cursor[result.ring[point]]++] = point;
  }
  for (std::size_t ring = 0; ring < result.ring_count; ++ring) {
    if (result.points_per_ring[ring] == 0)
      throw std::runtime_error("ring_id must enumerate contiguous rings.");
    Real rho_sum(0), z_sum(0), weight_sum(0);
    std::vector<Real> ring_phi;
    std::vector<Real> ring_weight;
    for (std::size_t member_index = result.member_start[ring];
         member_index < result.member_start[ring + 1]; ++member_index) {
      const std::size_t point = result.member[member_index];
      rho_sum += rho[point];
      z_sum += result.local[vector_index(point, 2, count)];
      weight_sum += Real(weight[point]);
      ring_phi.push_back(result.phi[point]);
      ring_weight.push_back(weight[point]);
      if (result.first_index[ring] == count ||
          result.phi[point] < result.phi[result.first_index[ring]])
        result.first_index[ring] = point;
    }
    const Real divisor(static_cast<double>(result.points_per_ring[ring]));
    result.ring_rho[ring] = rho_sum / divisor;
    result.ring_z[ring] = z_sum / divisor;
    result.ring_weight[ring] = weight_sum;
    const Real scale_value = std::max(
        Real(1), std::max(magnitude(result.ring_rho[ring]),
                          magnitude(result.ring_z[ring])));
    const Real tolerance = Real(geometry_tolerance) * scale_value;
    for (std::size_t member_index = result.member_start[ring];
         member_index < result.member_start[ring + 1]; ++member_index) {
      const std::size_t point = result.member[member_index];
      if (result.ring[point] == static_cast<int>(ring) &&
          (tolerance < magnitude(rho[point] - result.ring_rho[ring]) ||
           tolerance < magnitude(result.local[vector_index(point, 2, count)] -
                                 result.ring_z[ring])))
        throw std::runtime_error("A Modal Ring surface is not axisymmetric.");
    }
    std::sort(ring_phi.begin(), ring_phi.end());
    const Real step = two_pi / Real(static_cast<double>(ring_phi.size()));
    for (std::size_t index = 0; index < ring_phi.size(); ++index) {
      const Real delta=ring_phi[index]-ring_phi.front()-Real(static_cast<double>(index))*step;
      const Real error = atan2(sin(delta),cos(delta));
      if (Real(1e-10) < magnitude(error))
        throw std::runtime_error(
            "A Modal Ring is not uniformly sampled in phi.");
    }
    const Real average_weight = weight_sum / Real(static_cast<double>(ring_weight.size()));
    for (const Real& value : ring_weight)
      if (Real(1e-10)*std::max(Real(1),magnitude(value)) < magnitude(value-average_weight))
        throw std::runtime_error(
            "A Modal Ring does not have constant azimuth weights.");
  }
  return result;
}

static void rotate_global_to_local(const C input[3], const Real *rotation,
                                   C output[3]) {
  for (int local_component = 0; local_component < 3; ++local_component) {
    output[local_component] = zero_complex();
    for (int global_component = 0; global_component < 3; ++global_component)
      output[local_component] = add(
          output[local_component],
          scale(input[global_component],
                Real(rotation[global_component + 3 * local_component])));
  }
}

static void rotate_local_to_global(const C input[3], const Real *rotation,
                                   C output[3]) {
  for (int global_component = 0; global_component < 3; ++global_component) {
    output[global_component] = zero_complex();
    for (int local_component = 0; local_component < 3; ++local_component)
      output[global_component] = add(
          output[global_component],
          scale(input[local_component],
                Real(rotation[global_component + 3 * local_component])));
  }
}

static void cartesian_to_cylindrical(const C input[3], const Real &phi,
                                     C output[3]) {
  const Real cosine = cos(phi);
  const Real sine = sin(phi);
  output[0] = add(scale(input[0], cosine), scale(input[1], sine));
  output[1] = add(scale(input[0], -sine), scale(input[1], cosine));
  output[2] = input[2];
}

static void cylindrical_to_cartesian(const C input[3], const Real &phi,
                                     C output[3]) {
  const Real cosine = cos(phi);
  const Real sine = sin(phi);
  output[0] = sub(scale(input[0], cosine), scale(input[1], sine));
  output[1] = add(scale(input[0], sine), scale(input[1], cosine));
  output[2] = input[2];
}

static std::vector<int> available_modes(const Surface &surface) {
  const std::size_t minimum = *std::min_element(
      surface.points_per_ring.begin(), surface.points_per_ring.end());
  const int first = -static_cast<int>(minimum / 2);
  const int last = minimum % 2 == 0 ? static_cast<int>(minimum / 2) - 1
                                   : static_cast<int>(minimum / 2);
  std::vector<int> result;
  for (int mode = first; mode <= last; ++mode)
    result.push_back(mode);
  return result;
}

static std::vector<C> cylindrical_currents(
    const Surface &surface, const double *current_real,
    const double *current_imag, const Real *rotation,
    const drd_green_transport::Input &input) {
  std::vector<C> output(surface.point_count * 3);
  for (std::size_t point = 0; point < surface.point_count; ++point) {
    C global[3], local[3], cylindrical[3];
    for (int component = 0; component < 3; ++component) {
      const std::size_t index =
          vector_index(point, component, surface.point_count);
      global[component] =
          {Traits::load(input.real, input.real_exponent, index, surface.point_count * 3,
                        input.limbs, current_real[index], input.real_exponent_stride),
           Traits::load(input.imag, input.imag_exponent, index, surface.point_count * 3,
                        input.limbs, current_imag == nullptr ? 0.0 : current_imag[index],
                        input.imag_exponent_stride)};
    }
    rotate_global_to_local(global, rotation, local);
    cartesian_to_cylindrical(local, surface.phi[point], cylindrical);
    for (int component = 0; component < 3; ++component)
      output[vector_index(point, component, surface.point_count)] =
          cylindrical[component];
  }
  return output;
}

static std::vector<C> modal_coefficients(
    const Surface &surface, const std::vector<C> &current,
    const std::vector<int> &modes) {
  std::vector<C> output(surface.ring_count * 3 * modes.size());
  const std::ptrdiff_t jobs =
      static_cast<std::ptrdiff_t>(modes.size() * surface.ring_count);
  #pragma omp parallel for schedule(dynamic, 4) if (jobs > 1)
  for (std::ptrdiff_t job = 0; job < jobs; ++job) {
    drd_green_runtime::observe_loop();
    const std::size_t mode_index = static_cast<std::size_t>(job) / surface.ring_count;
    const std::size_t ring = static_cast<std::size_t>(job) % surface.ring_count;
    C sum[3] = {zero_complex(), zero_complex(), zero_complex()};
    for (std::size_t member_index = surface.member_start[ring];
         member_index < surface.member_start[ring + 1]; ++member_index) {
      const std::size_t point = surface.member[member_index];
      const C phase = cis(Real(-modes[mode_index]) * surface.phi[point]);
      for (int component = 0; component < 3; ++component)
        sum[component] = add(sum[component], mul(current[vector_index(
                                  point, component, surface.point_count)],
                              phase));
    }
    for (int component = 0; component < 3; ++component)
      output[(mode_index * surface.ring_count + ring) * 3 + component] =
          scale(sum[component], Real(1) /
                         Real(static_cast<double>(
                             surface.points_per_ring[ring])));
  }
  return output;
}

static std::vector<int> select_modes(
    const Surface &surface, const std::vector<int> &modes,
    const std::vector<C> &coefficients, const double *requested,
    std::size_t requested_count, double relative_tolerance) {
  if (requested_count != 0) {
    std::vector<int> selected;
    for (std::size_t index = 0; index < requested_count; ++index) {
      const int mode = static_cast<int>(std::llround(requested[index]));
      if (std::fabs(requested[index] - mode) > 0.0 ||
          std::find(modes.begin(), modes.end(), mode) == modes.end())
        throw std::runtime_error(
            "Requested m_values exceed the common Nyquist range.");
      if (std::find(selected.begin(), selected.end(), mode) == selected.end())
        selected.push_back(mode);
    }
    return selected;
  }
  std::vector<Real> energy(modes.size());
  Real maximum(0);
  for (std::size_t mode_index = 0; mode_index < modes.size(); ++mode_index) {
    Real value(0);
    for (std::size_t ring = 0; ring < surface.ring_count; ++ring)
      for (int component = 0; component < 3; ++component) {
        const C coefficient =
            coefficients[(mode_index * surface.ring_count + ring) * 3 +
                         component];
        value += surface.ring_weight[ring] *
                 (coefficient.r * coefficient.r +
                  coefficient.i * coefficient.i);
      }
    energy[mode_index] = value;
    if (maximum < value)
      maximum = value;
  }
  if (maximum == Real(0))
    return {modes.front()};
  const Real threshold = maximum * Real(relative_tolerance);
  std::vector<int> selected;
  for (std::size_t index = 0; index < modes.size(); ++index)
    if (energy[index] >= threshold)
      selected.push_back(modes[index]);
  return selected;
}

static Kernel kernel_quadrature(const Surface &source,
                                const double *requested,
                                std::size_t requested_count,
                                const Real *origin,
                                const Real *rotation) {
  Kernel kernel;
  if (requested_count != 0 && requested_count != 1 && requested_count != source.ring_count)
    throw std::runtime_error("kernel_phi_count must be scalar or one per ring.");
  if (requested_count == 0) {
    kernel.point_count = source.point_count;
    kernel.ring = source.ring;
    kernel.global = source.global;
    kernel.phi = source.phi;
    kernel.weight.resize(source.point_count);
    for (std::size_t point = 0; point < source.point_count; ++point)
      kernel.weight[point] = source.point_weight[point];
    return kernel;
  }
  std::vector<std::size_t> counts(source.ring_count);
  for (std::size_t ring = 0; ring < source.ring_count; ++ring) {
    const double value = requested_count == 1 ? requested[0] : requested[ring];
    const std::size_t count = static_cast<std::size_t>(std::llround(value));
    if (count < 3 || std::fabs(value - static_cast<double>(count)) > 0.0)
      throw std::runtime_error(
          "kernel_phi_count must contain integers greater than two.");
    counts[ring] = count;
    kernel.point_count += count;
  }
  if (requested_count != 1 && requested_count != source.ring_count)
    throw std::runtime_error(
        "kernel_phi_count must be scalar or have one value per ring.");
  kernel.ring.resize(kernel.point_count);
  kernel.global.resize(kernel.point_count * 3);
  kernel.phi.resize(kernel.point_count);
  kernel.weight.resize(kernel.point_count);
  const Real two_pi = Real(2) * Traits::pi();
  std::size_t cursor = 0;
  for (std::size_t ring = 0; ring < source.ring_count; ++ring) {
    for (std::size_t azimuth = 0; azimuth < counts[ring]; ++azimuth) {
      const std::size_t point = cursor++;
      kernel.ring[point] = static_cast<int>(ring);
      kernel.phi[point] =
          two_pi * Real(static_cast<double>(azimuth)) /
          Real(static_cast<double>(counts[ring]));
      const Real local[3] = {
          source.ring_rho[ring] * cos(kernel.phi[point]),
          source.ring_rho[ring] * sin(kernel.phi[point]),
          source.ring_z[ring]};
      for (int component = 0; component < 3; ++component) {
        Real global(origin[component]);
        for (int local_component = 0; local_component < 3;
             ++local_component)
          global += local[local_component] *
                    Real(rotation[component + 3 * local_component]);
        kernel.global[vector_index(point, component, kernel.point_count)] =
            global;
      }
      kernel.weight[point] =
          source.ring_weight[ring] /
          Real(static_cast<double>(counts[ring]));
    }
  }
  return kernel;
}

static bool direct_green(const Kernel &source, const std::vector<C> &current,
                         const std::vector<Real> &target,
                         std::size_t target_count, const Real &frequency,
                         const Real &wave_number, const Real &permeability,
                         bool calculate_electric, std::vector<C> &electric,
                         std::vector<C> &magnetic) {
  electric.assign(target_count * 3, zero_complex());
  magnetic.assign(target_count * 3, zero_complex());
  const Real pi = Traits::pi();
  const C electric_factor{Real(0),
                          -Real(2) * pi * frequency * permeability};
  std::atomic<bool> coincident(false);
#pragma omp parallel for schedule(static) if (target_count > 1 && !omp_in_parallel())
  for (std::ptrdiff_t target_index = 0;
       target_index < static_cast<std::ptrdiff_t>(target_count);
       ++target_index) {
    drd_green_runtime::observe_loop();
    C electric_sum[3] = {zero_complex(), zero_complex(), zero_complex()};
    C magnetic_sum[3] = {zero_complex(), zero_complex(), zero_complex()};
    for (std::size_t source_index = 0;
         source_index < source.point_count; ++source_index) {
      Real displacement[3], distance_squared(0);
      for (int component = 0; component < 3; ++component) {
        displacement[component] =
            target[vector_index(static_cast<std::size_t>(target_index),
                                component, target_count)] -
            source.global[vector_index(source_index, component,
                                       source.point_count)];
        distance_squared +=
            displacement[component] * displacement[component];
      }
      const Real distance = sqrt(distance_squared);
      if (distance == Real(0)) {
        coincident.store(true, std::memory_order_relaxed);
        continue;
      }
      Real direction[3] = {displacement[0] / distance,
                           displacement[1] / distance,
                           displacement[2] / distance};
      const Real kr = wave_number * distance;
      const C phase = scale(cis(-kr), Real(1) / (Real(4) * pi));
      const C one_i_kr{Real(1), kr};
      const C gradient_base =
          divide(scale(mul(phase, one_i_kr), Real(-1)), distance_squared);
      C gradient[3] = {scale(gradient_base, direction[0]),
                       scale(gradient_base, direction[1]),
                       scale(gradient_base, direction[2])};
      C source_current[3];
      for (int component = 0; component < 3; ++component)
        source_current[component] =
            current[vector_index(source_index, component,
                                 source.point_count)];
      const Real area = source.weight[source_index];
      magnetic_sum[0] = add(
          magnetic_sum[0],
          scale(sub(mul(gradient[1], source_current[2]),
                    mul(gradient[2], source_current[1])),
                area));
      magnetic_sum[1] = add(
          magnetic_sum[1],
          scale(sub(mul(gradient[2], source_current[0]),
                    mul(gradient[0], source_current[2])),
                area));
      magnetic_sum[2] = add(
          magnetic_sum[2],
          scale(sub(mul(gradient[0], source_current[1]),
                    mul(gradient[1], source_current[0])),
                area));
      if (calculate_electric) {
        const C green = divide(phase, distance);
        const C second_factor{Real(2) - kr * kr, Real(2) * kr};
        const C second_derivative =
            divide(mul(phase, second_factor), distance_squared * distance);
        const C radial_derivative = divide(gradient_base, distance);
        C radial = zero_complex();
        for (int component = 0; component < 3; ++component)
          radial = add(radial,
                       scale(source_current[component], direction[component]));
        for (int component = 0; component < 3; ++component) {
          const C radial_vector = scale(radial, direction[component]);
          const C transverse = sub(source_current[component], radial_vector);
          const C hessian =
              add(mul(second_derivative, radial_vector),
                  mul(radial_derivative, transverse));
          const C dyadic =
              add(mul(green, source_current[component]),
                  scale(hessian, Real(1) / (wave_number * wave_number)));
          electric_sum[component] =
              add(electric_sum[component], scale(dyadic, area));
        }
      }
    }
    for (int component = 0; component < 3; ++component) {
      const std::size_t index = vector_index(
          static_cast<std::size_t>(target_index), component, target_count);
      magnetic[index] = magnetic_sum[component];
      if (calculate_electric)
        electric[index] = mul(electric_sum[component], electric_factor);
    }
  }
  return !coincident.load(std::memory_order_relaxed);
}

static void operator_product(const Kernel& kernel, const std::vector<std::vector<std::size_t>>& members,
    const std::vector<Real>& representative, const Real* rotation, const std::vector<C>& coefficients,
    std::size_t coefficient_mode, int mode, std::size_t index, std::size_t nt,
    Real f, Real k, Real mu, bool ce, const RingOperator& op, std::vector<C>& e, std::vector<C>& h) {
  const std::size_t ns=members.size(), width=3*nt;
  const bool hit=op.read.real!=nullptr;
  e.assign(width,zero_complex());h.assign(width,zero_complex());
  for(std::size_t j=0;j<ns;++j) {
    Kernel ring;
    if(!hit) {
      ring.point_count=members[j].size();
      ring.global.resize(3*ring.point_count);
      for(std::size_t i=0;i<ring.point_count;++i) {
        const auto row=members[j][i];
        ring.phi.push_back(kernel.phi[row]);
        ring.weight.push_back(kernel.weight[row]);
        for(int a=0;a<3;++a)
          ring.global[vector_index(i,a,ring.point_count)]=kernel.global[vector_index(row,a,kernel.point_count)];
      }
    }
    for(int col=0;col<3;++col) {
      const C value=coefficients[(coefficient_mode*ns+j)*3+col];
      std::vector<C> E,H;
      if(!hit) {
        // Unit current for this cylindrical column. Use the original dyadic
        // integration including the original radial and azimuthal weights.
        std::vector<C> J(3*ring.point_count);
        for(std::size_t i=0;i<ring.point_count;++i) {
          C a[3]={zero_complex(),zero_complex(),zero_complex()},local[3],global[3];
          a[col]=cis(Real(mode)*ring.phi[i]);
          cylindrical_to_cartesian(a,ring.phi[i],local);
          rotate_local_to_global(local,rotation,global);
          for(int b=0;b<3;++b)J[vector_index(i,b,ring.point_count)]=global[b];
        }
        if(!direct_green(ring,J,representative,nt,f,k,mu,ce,E,H))
          throw std::runtime_error("Source and target points must not coincide.");
      }
      for(int field=0;field<1+int(ce);++field) {
        const auto base=(((index*ns+j)*3+col)*(1+int(ce))+field)*width;
        auto& dst=field?e:h;
        for(std::size_t t=0;t<width;++t){
          const auto q=base+t;C v;
          if(hit) {
            const auto& p=op.read;
            v.r=Traits::load(p.real,p.real_exponent,q,op.count,p.limbs,p.real[q],p.real_exponent_stride);
            v.i=Traits::load(p.imag,p.imag_exponent,q,op.count,p.limbs,p.imag[q],p.imag_exponent_stride);
          } else {
            const auto& p=op.write;v=field?E[t]:H[t];
            Traits::store(v.r,p.real,p.real_exponent,q,op.count,p.limbs);
            Traits::store(v.i,p.imag,p.imag_exponent,q,op.count,p.limbs);
          }
          dst[t]=add(dst[t],mul(v,value));
        }
      }
    }
  }
}

static void solve_selected(
    const Real *source_xyz,
    const double *current_real, const double *current_imag,
    const Real *source_weight, const double *source_ring,
    std::size_t source_count, const Real *target_xyz,
    const Real *target_normal, const Real *target_weight,
    const double *target_ring, std::size_t target_count,
    const Real *axis_origin,
    const Real *axis_rotation, const double *requested_modes,
    std::size_t requested_mode_count, double mode_tolerance,
    const double *kernel_phi_count, std::size_t kernel_phi_count_size,
    double geometry_tolerance, Real frequency, Real wave_number,
    Real permeability, bool calculate_electric, bool calculate_magnetic,
    bool calculate_current, double *electric_real, double *electric_imag,
    double *magnetic_real, double *magnetic_imag, double *current_out_real,
    double *current_out_imag, std::vector<int> &selected_modes,
    const drd_green_transport::Input &input,
    const drd_green_transport::Output *output, const RingOperator& op) {
  const Surface source = describe_surface(
      source_xyz, source_weight, source_ring, source_count, axis_origin,
      axis_rotation, geometry_tolerance);
  const Surface target = describe_surface(
      target_xyz, target_weight, target_ring, target_count,
      axis_origin, axis_rotation, geometry_tolerance);
  const std::vector<int> modes = available_modes(source);
  const std::vector<C> source_cylindrical = cylindrical_currents(
      source, current_real, current_imag, axis_rotation, input);
  std::vector<int> coefficient_modes = modes;
  if (requested_mode_count != 0) {
    selected_modes = select_modes(source, modes, {}, requested_modes,
                                  requested_mode_count, mode_tolerance);
    coefficient_modes = selected_modes;
  }
  const std::vector<C> coefficients =
      modal_coefficients(source, source_cylindrical, coefficient_modes);
  if (requested_mode_count == 0)
    selected_modes = select_modes(source, modes, coefficients, requested_modes,
                                  requested_mode_count, mode_tolerance);
  const Kernel kernel = kernel_quadrature(
      source, kernel_phi_count, kernel_phi_count_size, axis_origin,
      axis_rotation);
  std::vector<Real> representative(target.ring_count * 3);
  for (std::size_t ring = 0; ring < target.ring_count; ++ring)
    for (int component = 0; component < 3; ++component)
      representative[vector_index(ring, component, target.ring_count)] =
          target.global[vector_index(target.first_index[ring], component,
                                     target.point_count)];
  std::vector<std::vector<std::size_t>> members;
  if(op.count) {
    if(op.count!=selected_modes.size()*source.ring_count*target.ring_count*9*(1+int(calculate_electric)))
      throw std::runtime_error("Mismatched Green operator dimensions.");
    members.resize(source.ring_count);
    if(!op.read.real)
      for(std::size_t i=0;i<kernel.point_count;++i)members[kernel.ring[i]].push_back(i);
  }
  std::vector<C> modal_e(target.ring_count * 3 * selected_modes.size());
  std::vector<C> modal_h(target.ring_count * 3 * selected_modes.size());
  const auto solve_mode = [&](std::size_t selected_index) {
    const int mode = selected_modes[selected_index];
    const auto found = std::find(coefficient_modes.begin(), coefficient_modes.end(), mode);
    const std::size_t coefficient_mode =
        static_cast<std::size_t>(std::distance(coefficient_modes.begin(), found));
    std::vector<C> representative_e, representative_h;
    if(op.count) {
      operator_product(kernel,members,representative,axis_rotation,coefficients,
          coefficient_mode,mode,selected_index,target.ring_count,frequency,wave_number,
          permeability,calculate_electric,op,representative_e,representative_h);
    } else {
    std::vector<C> mode_current(kernel.point_count * 3);
    #pragma omp parallel for schedule(static) if (kernel.point_count > 16)
    for (std::ptrdiff_t point = 0; point < static_cast<std::ptrdiff_t>(kernel.point_count); ++point) {
      drd_green_runtime::observe_loop();
      C cylindrical[3], local[3], global[3];
      const C phase = cis(Real(mode) * kernel.phi[point]);
      for (int component = 0; component < 3; ++component)
        cylindrical[component] = mul(
            coefficients[(coefficient_mode * source.ring_count +
                          static_cast<std::size_t>(kernel.ring[point])) *
                             3 +
                         component],
            phase);
      cylindrical_to_cartesian(cylindrical, kernel.phi[point], local);
      rotate_local_to_global(local, axis_rotation, global);
      for (int component = 0; component < 3; ++component)
        mode_current[vector_index(point, component, kernel.point_count)] =
            global[component];
    }
    if (!direct_green(kernel, mode_current, representative,
                      target.ring_count, Real(frequency), Real(wave_number),
                      Real(permeability), calculate_electric,
                      representative_e, representative_h))
      throw std::runtime_error(
          "Source and target points must not coincide.");
    }
    for (std::size_t ring = 0; ring < target.ring_count; ++ring) {
      const Real first_phi = target.phi[target.first_index[ring]];
      const C phase_to_zero = cis(Real(-mode) * first_phi);
      C global_e[3], global_h[3], local_e[3], local_h[3];
      C cylindrical_e[3], cylindrical_h[3];
      for (int component = 0; component < 3; ++component) {
        global_e[component] = representative_e[vector_index(
            ring, component, target.ring_count)];
        global_h[component] = representative_h[vector_index(
            ring, component, target.ring_count)];
      }
      rotate_global_to_local(global_e, axis_rotation, local_e);
      rotate_global_to_local(global_h, axis_rotation, local_h);
      cartesian_to_cylindrical(local_e, first_phi, cylindrical_e);
      cartesian_to_cylindrical(local_h, first_phi, cylindrical_h);
      for (int component = 0; component < 3; ++component) {
        const std::size_t index =
            (selected_index * target.ring_count + ring) * 3 + component;
        modal_e[index] = mul(cylindrical_e[component], phase_to_zero);
        modal_h[index] = mul(cylindrical_h[component], phase_to_zero);
      }
    }
  };
  if (op.count && selected_modes.size()>1) {
    // Independent operator slices: one team for the entire build/product,
    // not a new team per source ring, mode and cylindrical component.
    std::exception_ptr failure;
    #pragma omp parallel for schedule(static)
    for (std::ptrdiff_t i=0;i<static_cast<std::ptrdiff_t>(selected_modes.size());++i) {
      try {
        drd_green_runtime::observe_loop();
        solve_mode(i);
      } catch (...) {
        #pragma omp critical(drd_green_operator_failure)
        {
          if (!failure) failure=std::current_exception();
        }
      }
    }
    if (failure) std::rethrow_exception(failure);
  } else {
    for (std::size_t i=0;i<selected_modes.size();++i) solve_mode(i);
  }
  if (calculate_current)
    for (std::size_t point = 0; point < target_count; ++point) {
      const Real nx = target_normal[vector_index(point, 0, target_count)];
      const Real ny = target_normal[vector_index(point, 1, target_count)];
      const Real nz = target_normal[vector_index(point, 2, target_count)];
      if (nx == Real(0) && ny == Real(0) && nz == Real(0))
        throw std::runtime_error("Target normals must be finite and nonzero.");
    }
#pragma omp parallel for schedule(static) if (target_count > 16)
  for (std::ptrdiff_t point_index = 0;
       point_index < static_cast<std::ptrdiff_t>(target_count);
       ++point_index) {
    drd_green_runtime::observe_loop();
    const std::size_t point = static_cast<std::size_t>(point_index);
    C cylindrical_e[3] = {zero_complex(), zero_complex(), zero_complex()};
    C cylindrical_h[3] = {zero_complex(), zero_complex(), zero_complex()};
    const std::size_t ring = static_cast<std::size_t>(target.ring[point]);
    for (std::size_t mode_index = 0; mode_index < selected_modes.size();
         ++mode_index) {
      const C phase = cis(Real(selected_modes[mode_index]) * target.phi[point]);
      for (int component = 0; component < 3; ++component) {
        const std::size_t modal_index =
            (mode_index * target.ring_count + ring) * 3 + component;
        cylindrical_e[component] =
            add(cylindrical_e[component], mul(modal_e[modal_index], phase));
        cylindrical_h[component] =
            add(cylindrical_h[component], mul(modal_h[modal_index], phase));
      }
    }
    C local_e[3], local_h[3], global_e[3], global_h[3];
    cylindrical_to_cartesian(cylindrical_e, target.phi[point], local_e);
    cylindrical_to_cartesian(cylindrical_h, target.phi[point], local_h);
    rotate_local_to_global(local_e, axis_rotation, global_e);
    rotate_local_to_global(local_h, axis_rotation, global_h);
    C output_current[3] = {zero_complex(), zero_complex(), zero_complex()};
    if (calculate_current) {
      Real normal[3] = {
          Real(target_normal[vector_index(point, 0, target_count)]),
          Real(target_normal[vector_index(point, 1, target_count)]),
          Real(target_normal[vector_index(point, 2, target_count)])};
      const Real normal_length = sqrt(normal[0] * normal[0] +
                                      normal[1] * normal[1] +
                                      normal[2] * normal[2]);
      for (Real &component : normal)
        component = component / normal_length;
      output_current[0] = scale(
          sub(scale(global_h[2], normal[1]),
              scale(global_h[1], normal[2])),
          Real(2));
      output_current[1] = scale(
          sub(scale(global_h[0], normal[2]),
              scale(global_h[2], normal[0])),
          Real(2));
      output_current[2] = scale(
          sub(scale(global_h[1], normal[0]),
              scale(global_h[0], normal[1])),
          Real(2));
    }
    for (int component = 0; component < 3; ++component) {
      const std::size_t index = vector_index(point, component, target_count);
      if (output) {
        const C values[3] = {global_e[component], global_h[component], output_current[component]};
        for (int field = 0; field < 3; ++field) {
          Traits::store(values[field].r, output[field].real, output[field].real_exponent,
                        index, target_count * 3, output[field].limbs);
          Traits::store(values[field].i, output[field].imag, output[field].imag_exponent,
                        index, target_count * 3, output[field].limbs);
        }
      }
      electric_real[index] =
          calculate_electric ? global_e[component].r.value() : 0.0;
      electric_imag[index] =
          calculate_electric ? global_e[component].i.value() : 0.0;
      magnetic_real[index] =
          calculate_magnetic ? global_h[component].r.value() : 0.0;
      magnetic_imag[index] =
          calculate_magnetic ? global_h[component].i.value() : 0.0;
      current_out_real[index] =
          calculate_current ? output_current[component].r.value() : 0.0;
      current_out_imag[index] =
          calculate_current ? output_current[component].i.value() : 0.0;
    }
  }
}


static std::vector<Real> load_vector(const drd_green_transport::Input& p,
                                     const double* fallback,std::size_t n) {
  std::vector<Real> values(n);
  for(std::size_t i=0;i<n;++i)
    values[i]=drd_green_transport::real<Traits>(p,i,n,fallback?fallback[i]:0);
  return values;
}

// Optional source-only diagnostics. The established solve path is unchanged.
static void analyse_modes(const double* xyz,const double* jr,const double* ji,
    const double* weights,const double* rings,std::size_t count,
    const double* axis_origin,const double* axis_rotation,const double* requested,
    std::size_t requested_count,double tolerance,const drd_green_transport::Input& input,
    const drd_green_transport::Parameters& parameters,double* visible,
    const drd_green_transport::Output& output,std::vector<int>& modes) {
  drd_green_runtime::begin_call();
  const auto sx=load_vector(parameters.source_xyz,xyz,count*3);
  const auto sw=load_vector(parameters.source_weight,weights,count);
  const auto origin=load_vector(parameters.origin,axis_origin,3);
  const auto rotation=load_vector(parameters.rotation,axis_rotation,9);
  const auto surface=describe_surface(sx.data(),sw.data(),rings,count,origin.data(),rotation.data(),tolerance);
  for(int i=0;i<3;++i) for(int j=0;j<3;++j) {
    Real dot(0);for(int c=0;c<3;++c) dot+=rotation[c+3*i]*rotation[c+3*j];
    if(Real(1e-10)<magnitude(dot-Real(i==j?1:0))) throw std::runtime_error("Modal rotation must be orthonormal.");
  }
  const Real determinant=rotation[0]*(rotation[4]*rotation[8]-rotation[7]*rotation[5])
      -rotation[3]*(rotation[1]*rotation[8]-rotation[7]*rotation[2])
      +rotation[6]*(rotation[1]*rotation[5]-rotation[4]*rotation[2]);
  if(!(Real(0)<determinant)) throw std::runtime_error("Modal rotation must be proper.");
  const auto available=available_modes(surface);
  modes=select_modes(surface,available,{},requested,requested_count,0);
  const auto current=cylindrical_currents(surface,jr,ji,rotation.data(),input);
  const auto coefficients=modal_coefficients(surface,current,modes);
  for(std::size_t m=0;m<modes.size();++m) {
    Real energy(0);
    for(std::size_t r=0;r<surface.ring_count;++r) for(int c=0;c<3;++c) {
      const C z=coefficients[(m*surface.ring_count+r)*3+c];
      energy+=surface.ring_weight[r]*(z.r*z.r+z.i*z.i);
    }
    visible[m]=energy.value();
    Traits::store(energy,output.real,output.real_exponent,m,modes.size()*3,output.limbs);
  }
}

static void solve(
    const double *source_xyz,
    const double *current_real, const double *current_imag,
    const double *source_weight, const double *source_ring,
    std::size_t source_count, const double *target_xyz,
    const double *target_normal, const double *target_weight,
    const double *target_ring, std::size_t target_count,
    const double *axis_origin,
    const double *axis_rotation, const double *requested_modes,
    std::size_t requested_mode_count, double mode_tolerance,
    const double *kernel_phi_count, std::size_t kernel_phi_count_size,
    double geometry_tolerance, double frequency, double wave_number,
    double permeability, bool calculate_electric, bool calculate_magnetic,
    bool calculate_current, double *electric_real, double *electric_imag,
    double *magnetic_real, double *magnetic_imag, double *current_out_real,
    double *current_out_imag, std::vector<int> &selected_modes,
    const drd_green_transport::Input &input,
    const drd_green_transport::Output *output,
    const drd_green_transport::Parameters &parameters = {}, bool direct = false,
    const RingOperator& op = {}) {
  drd_green_runtime::begin_call();
  const auto sx=load_vector(parameters.source_xyz,source_xyz,source_count*3);
  const auto tx=load_vector(parameters.target_xyz,target_xyz,target_count*3);
  const auto sw=load_vector(parameters.source_weight,source_weight,source_count);
  const auto tw=load_vector(parameters.target_weight,target_weight,target_count);
  const auto normals=load_vector(parameters.normal,target_normal,target_count*3);
  const auto origin=load_vector(parameters.origin,axis_origin,3);
  const auto rotation=load_vector(parameters.rotation,axis_rotation,9);
  const Real f=drd_green_transport::real<Traits>(parameters.frequency,0,1,frequency);
  const Real k=drd_green_transport::real<Traits>(parameters.wave_number,0,1,wave_number);
  const Real mu=drd_green_transport::real<Traits>(parameters.permeability,0,1,permeability);
  for(const Real& w:sw)
    if(!(Real(0)<w)) throw std::runtime_error("Source weights must be positive.");
  if(calculate_electric && k==Real(0))
    throw std::runtime_error("Electric Green evaluation requires nonzero wave number.");
  if(calculate_current) for(std::size_t p=0;p<target_count;++p)
    if(normals[p]==Real(0) && normals[p+target_count]==Real(0) && normals[p+2*target_count]==Real(0))
      throw std::runtime_error("Target normals must be nonzero.");
  if(!direct) {
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) {
      Real dot(0);
      for(int c=0;c<3;++c) dot+=rotation[c+3*i]*rotation[c+3*j];
      if(Real(1e-10)<magnitude(dot-Real(i==j?1:0)))
        throw std::runtime_error("Modal rotation must be orthonormal.");
    }
    const Real determinant=rotation[0]*(rotation[4]*rotation[8]-rotation[7]*rotation[5])
        -rotation[3]*(rotation[1]*rotation[8]-rotation[7]*rotation[2])
        +rotation[6]*(rotation[1]*rotation[5]-rotation[4]*rotation[2]);
    if(!(Real(0)<determinant)) throw std::runtime_error("Modal rotation must be proper.");
  }
  if(direct) {
    Kernel kernel;
    kernel.point_count=source_count; kernel.global=sx; kernel.weight=sw;
    std::vector<C> current(source_count*3),electric,magnetic;
    for(std::size_t i=0;i<current.size();++i) {
      current[i]={Traits::load(input.real,input.real_exponent,i,current.size(),input.limbs,
                              current_real[i],input.real_exponent_stride),
                  Traits::load(input.imag,input.imag_exponent,i,current.size(),input.limbs,
                              current_imag?current_imag[i]:0,input.imag_exponent_stride)};
    }
    direct_green(kernel,current,tx,target_count,f,k,mu,calculate_electric,electric,magnetic);
    for(std::size_t point=0;point<target_count;++point) {
      C j[3]={zero_complex(),zero_complex(),zero_complex()};
      if(calculate_current) {
        Real n[3]={normals[point],normals[point+target_count],normals[point+2*target_count]};
        const Real length=sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]);
        for(auto& a:n) a=a/length;
        for(int c=0;c<3;++c)
          j[c]=scale(sub(scale(magnetic[point+target_count*((c+2)%3)],n[(c+1)%3]),
                         scale(magnetic[point+target_count*((c+1)%3)],n[(c+2)%3])),Real(2));
      }
      for(int c=0;c<3;++c) {
        const std::size_t i=point+target_count*c;
        const C fields[3]={calculate_electric?electric[i]:zero_complex(),
                           calculate_magnetic?magnetic[i]:zero_complex(),j[c]};
        double* re[3]={electric_real,magnetic_real,current_out_real};
        double* im[3]={electric_imag,magnetic_imag,current_out_imag};
        for(int f=0;f<3;++f) {
          re[f][i]=fields[f].r.value(); im[f][i]=fields[f].i.value();
          Traits::store(fields[f].r,output[f].real,output[f].real_exponent,i,target_count*3,output[f].limbs);
          Traits::store(fields[f].i,output[f].imag,output[f].imag_exponent,i,target_count*3,output[f].limbs);
        }
      }
    }
    selected_modes.clear();
    return;
  }
  solve_selected(sx.data(),current_real,current_imag,sw.data(),source_ring,source_count,
      tx.data(),normals.data(),tw.data(),target_ring,target_count,origin.data(),rotation.data(),
      requested_modes,requested_mode_count,mode_tolerance,kernel_phi_count,kernel_phi_count_size,
      geometry_tolerance,f,k,mu,calculate_electric,calculate_magnetic,calculate_current,
      electric_real,electric_imag,magnetic_real,magnetic_imag,current_out_real,current_out_imag,
      selected_modes,input,output,op);
}

};
} // namespace drd_green_modal
