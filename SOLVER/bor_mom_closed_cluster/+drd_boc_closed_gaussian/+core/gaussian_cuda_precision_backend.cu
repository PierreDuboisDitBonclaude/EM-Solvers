#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>

#if defined(_WIN32)
#define DRD_EXPORT extern "C" __declspec(dllexport)
#else
#define DRD_EXPORT extern "C"
#endif

namespace {

struct Complex64 {
  double real;
  double imag;
};

__device__ Complex64 c64_add(Complex64 first, Complex64 second) {
  return {first.real + second.real, first.imag + second.imag};
}
__device__ Complex64 c64_subtract(Complex64 first, Complex64 second) {
  return {first.real - second.real, first.imag - second.imag};
}
__device__ Complex64 c64_multiply(Complex64 first, Complex64 second) {
  return {first.real * second.real - first.imag * second.imag,
          first.real * second.imag + first.imag * second.real};
}
__device__ Complex64 c64_scale(Complex64 value, double factor) {
  return {value.real * factor, value.imag * factor};
}
__device__ Complex64 c64_divide(Complex64 first, Complex64 second) {
  const double denominator =
      second.real * second.real + second.imag * second.imag;
  return {(first.real * second.real + first.imag * second.imag) / denominator,
          (first.imag * second.real - first.real * second.imag) / denominator};
}
__device__ Complex64 c64_sqrt(Complex64 value) {
  const double magnitude = hypot(value.real, value.imag);
  const double real_part =
      sqrt(fmax(0.0, 0.5 * (magnitude + value.real)));
  double imag_part = sqrt(fmax(0.0, 0.5 * (magnitude - value.real)));
  if (value.imag < 0.0)
    imag_part = -imag_part;
  return {real_part, imag_part};
}
__device__ Complex64 c64_exp(Complex64 value) {
  const double magnitude = exp(value.real);
  double sine = 0.0;
  double cosine = 0.0;
  sincos(value.imag, &sine, &cosine);
  return {magnitude * cosine, magnitude * sine};
}

__device__ void c64_cross(Complex64 *output, const Complex64 *first,
                          const Complex64 *second) {
  output[0] = c64_subtract(c64_multiply(first[1], second[2]),
                           c64_multiply(first[2], second[1]));
  output[1] = c64_subtract(c64_multiply(first[2], second[0]),
                           c64_multiply(first[0], second[2]));
  output[2] = c64_subtract(c64_multiply(first[0], second[1]),
                           c64_multiply(first[1], second[0]));
}

__device__ void c64_csp_pair(
    const Complex64 *radius_vector, Complex64 radius, Complex64 q1,
    Complex64 q2, const double *electric_orientation,
    const double *magnetic_orientation, double impedance, Complex64 *electric,
    Complex64 *magnetic) {
  Complex64 electric_vector[3], magnetic_vector[3];
  Complex64 electric_dot{0.0, 0.0}, magnetic_dot{0.0, 0.0};
  for (int component = 0; component < 3; ++component) {
    electric_vector[component] = {electric_orientation[component], 0.0};
    magnetic_vector[component] = {magnetic_orientation[component], 0.0};
    electric_dot = c64_add(
        electric_dot,
        c64_scale(radius_vector[component], electric_orientation[component]));
    magnetic_dot = c64_add(
        magnetic_dot,
        c64_scale(radius_vector[component], magnetic_orientation[component]));
  }
  Complex64 radius_cross_electric[3], radius_cross_magnetic[3];
  Complex64 transverse_electric[3], transverse_magnetic[3];
  c64_cross(radius_cross_electric, radius_vector, electric_vector);
  c64_cross(radius_cross_magnetic, radius_vector, magnetic_vector);
  c64_cross(transverse_electric, radius_cross_electric, radius_vector);
  c64_cross(transverse_magnetic, radius_cross_magnetic, radius_vector);
  const Complex64 radius_squared = c64_multiply(radius, radius);
  const Complex64 one{1.0, 0.0};
  for (int component = 0; component < 3; ++component) {
    const Complex64 electric_radial = c64_multiply(
        c64_scale(radius_vector[component], 2.0),
        c64_multiply(q1, electric_dot));
    const Complex64 electric_transverse = c64_multiply(
        transverse_electric[component], c64_subtract(one, q1));
    const Complex64 electric_magnetic = c64_multiply(
        c64_divide(radius_cross_magnetic[component], radius), q2);
    electric[component] = c64_subtract(
        c64_divide(c64_add(electric_radial, electric_transverse),
                   radius_squared),
        electric_magnetic);

    const Complex64 magnetic_radial = c64_multiply(
        c64_scale(radius_vector[component], 2.0),
        c64_multiply(q1, magnetic_dot));
    const Complex64 magnetic_transverse = c64_multiply(
        transverse_magnetic[component], c64_subtract(one, q1));
    const Complex64 magnetic_electric = c64_multiply(
        c64_divide(radius_cross_electric[component], radius), q2);
    magnetic[component] = c64_scale(
        c64_add(magnetic_electric,
                c64_divide(c64_add(magnetic_radial, magnetic_transverse),
                           radius_squared)),
        1.0 / impedance);
  }
}

__global__ void gaussian_compact_parameters(
    double taper_db, double angle_deg, double wave_number, double impedance,
    double target_power, const double *nodes, const double *weights,
    long long quadrature_count, double *visible, double *components,
    long long *exponents) {
  if (blockIdx.x != 0 || threadIdx.x != 0)
    return;
  constexpr double pi = 3.141592653589793238462643383279502884;
  const double angle = angle_deg * pi / 180.0;
  const double cosine_angle = cos(angle);
  const double b =
      (20.0 * log((1.0 + cosine_angle) / 2.0) / log(10.0) - taper_db) /
      (20.0 * wave_number * (1.0 - cosine_angle) / log(10.0));
  double sum = 0.0;
  for (long long index = 0; index < quadrature_count; ++index) {
    const double one_plus_node = 1.0 + nodes[index];
    sum += weights[index] *
           exp(2.0 * wave_number * b * nodes[index]) *
           one_plus_node * one_plus_node;
  }
  const double unnormalized =
      pi * sum / (impedance * wave_number * wave_number);
  const double normalization = sqrt(target_power / unnormalized);
  visible[0] = normalization;
  visible[1] = unnormalized;
  visible[2] = b;
  components[0] = normalization;
  components[1] = unnormalized;
  components[2] = b;
  exponents[0] = exponents[1] = exponents[2] = 0;
}

__global__ void gaussian_compact_field(
    const double *xyz, long long point_count, const double *position,
    const double *rotation, int polarization, bool far_field,
    double wave_number, double impedance, const double *normal,
    bool calculate_current, const double *parameters, double *electric_real,
    double *electric_imag, double *magnetic_real, double *magnetic_imag,
    double *current_real, double *current_imag, int *invalid) {
  const long long point =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (point >= point_count)
    return;
  const double normalization = parameters[0];
  const double b = parameters[2];
  double global[3] = {
      xyz[point] - position[0],
      xyz[point + point_count] - position[1],
      xyz[point + 2 * point_count] - position[2]};
  double local[3] = {0.0, 0.0, 0.0};
  for (int local_index = 0; local_index < 3; ++local_index)
    for (int global_index = 0; global_index < 3; ++global_index)
      local[local_index] +=
          global[global_index] * rotation[global_index + 3 * local_index];
  const double rho = hypot(local[0], local[1]);
  const double radius = hypot(rho, local[2]);
  if (!(radius > 0.0)) {
    atomicExch(invalid, 1);
    return;
  }
  const double cosine_phi = rho == 0.0 ? 1.0 : local[0] / rho;
  const double sine_phi = rho == 0.0 ? 0.0 : local[1] / rho;
  const double cosine_theta = local[2] / radius;
  const double sine_theta = rho / radius;
  Complex64 electric_local[3] = {};
  Complex64 magnetic_local[3] = {};

  if (far_field) {
    const double theta_vector[3] = {
        cosine_theta * cosine_phi, cosine_theta * sine_phi, -sine_theta};
    const double phi_vector[3] = {-sine_phi, cosine_phi, 0.0};
    const Complex64 common = c64_scale(
        c64_exp({0.0, -wave_number * radius}),
        normalization / (wave_number * radius) *
            exp(wave_number * b * cosine_theta) *
            (1.0 + cosine_theta));
    Complex64 electric_theta, electric_phi;
    if (polarization == 1) {
      electric_theta = c64_scale(common, cosine_phi);
      electric_phi = c64_scale(common, -sine_phi);
    } else if (polarization == 2) {
      electric_theta = c64_scale(common, sine_phi);
      electric_phi = c64_scale(common, cosine_phi);
    } else {
      const Complex64 azimuth{
          cosine_phi, polarization == 3 ? -sine_phi : sine_phi};
      electric_theta = c64_scale(c64_multiply(common, azimuth),
                                 1.0 / sqrt(2.0));
      electric_phi = c64_multiply(
          electric_theta,
          {0.0, polarization == 3 ? -1.0 : 1.0});
    }
    for (int component = 0; component < 3; ++component) {
      electric_local[component] = c64_add(
          c64_scale(electric_theta, theta_vector[component]),
          c64_scale(electric_phi, phi_vector[component]));
      const Complex64 magnetic_theta =
          c64_scale(electric_phi, -1.0 / impedance);
      const Complex64 magnetic_phi =
          c64_scale(electric_theta, 1.0 / impedance);
      magnetic_local[component] = c64_add(
          c64_scale(magnetic_theta, theta_vector[component]),
          c64_scale(magnetic_phi, phi_vector[component]));
    }
  } else {
    Complex64 radius_vector[3] = {
        {local[0], 0.0}, {local[1], 0.0}, {local[2], b}};
    const Complex64 radius_csp = c64_sqrt(
        c64_add(c64_add(c64_multiply(radius_vector[0], radius_vector[0]),
                        c64_multiply(radius_vector[1], radius_vector[1])),
                c64_multiply(radius_vector[2], radius_vector[2])));
    const Complex64 kr = c64_scale(radius_csp, wave_number);
    const Complex64 inverse = c64_divide({1.0, 0.0}, kr);
    const Complex64 q1 = c64_add(c64_multiply({0.0, 1.0}, inverse),
                                 c64_multiply(inverse, inverse));
    const Complex64 q2 =
        c64_subtract({1.0, 0.0}, c64_multiply({0.0, 1.0}, inverse));
    const double electric_x[3] = {1.0, 0.0, 0.0};
    const double magnetic_x[3] = {0.0, 1.0, 0.0};
    const double electric_y[3] = {0.0, 1.0, 0.0};
    const double magnetic_y[3] = {-1.0, 0.0, 0.0};
    Complex64 ex[3], hx[3], ey[3], hy[3];
    c64_csp_pair(radius_vector, radius_csp, q1, q2, electric_x,
                 magnetic_x, impedance, ex, hx);
    if (polarization == 1) {
      for (int component = 0; component < 3; ++component) {
        electric_local[component] = ex[component];
        magnetic_local[component] = hx[component];
      }
    } else {
      c64_csp_pair(radius_vector, radius_csp, q1, q2, electric_y,
                   magnetic_y, impedance, ey, hy);
      const Complex64 factor =
          polarization == 2
              ? Complex64{1.0, 0.0}
              : Complex64{0.0, polarization == 3 ? -1.0 : 1.0};
      for (int component = 0; component < 3; ++component) {
        if (polarization == 2) {
          electric_local[component] = ey[component];
          magnetic_local[component] = hy[component];
        } else {
          electric_local[component] = c64_scale(
              c64_add(ex[component], c64_multiply(factor, ey[component])),
              1.0 / sqrt(2.0));
          magnetic_local[component] = c64_scale(
              c64_add(hx[component], c64_multiply(factor, hy[component])),
              1.0 / sqrt(2.0));
        }
      }
    }
    const Complex64 scalar = c64_scale(
        c64_divide(
            c64_exp(c64_multiply({0.0, -wave_number}, radius_csp)), kr),
        normalization);
    for (int component = 0; component < 3; ++component) {
      electric_local[component] =
          c64_multiply(electric_local[component], scalar);
      magnetic_local[component] =
          c64_multiply(magnetic_local[component], scalar);
    }
  }

  Complex64 electric[3] = {};
  Complex64 magnetic[3] = {};
  Complex64 surface_current[3] = {};
  for (int global_index = 0; global_index < 3; ++global_index)
    for (int local_index = 0; local_index < 3; ++local_index) {
      electric[global_index] = c64_add(
          electric[global_index],
          c64_scale(electric_local[local_index],
                    rotation[global_index + 3 * local_index]));
      magnetic[global_index] = c64_add(
          magnetic[global_index],
          c64_scale(magnetic_local[local_index],
                    rotation[global_index + 3 * local_index]));
    }
  if (calculate_current) {
    double unit_normal[3] = {
        normal[point], normal[point + point_count],
        normal[point + 2 * point_count]};
    const double length =
        hypot(hypot(unit_normal[0], unit_normal[1]), unit_normal[2]);
    if (!(length > 0.0)) {
      atomicExch(invalid, 2);
      return;
    }
    for (int component = 0; component < 3; ++component)
      unit_normal[component] /= length;
    surface_current[0] = c64_scale(
        c64_subtract(c64_scale(magnetic[2], unit_normal[1]),
                     c64_scale(magnetic[1], unit_normal[2])), 2.0);
    surface_current[1] = c64_scale(
        c64_subtract(c64_scale(magnetic[0], unit_normal[2]),
                     c64_scale(magnetic[2], unit_normal[0])), 2.0);
    surface_current[2] = c64_scale(
        c64_subtract(c64_scale(magnetic[1], unit_normal[0]),
                     c64_scale(magnetic[0], unit_normal[1])), 2.0);
  }
  for (int component = 0; component < 3; ++component) {
    const long long index = point + point_count * component;
    electric_real[index] = electric[component].real;
    electric_imag[index] = electric[component].imag;
    magnetic_real[index] = magnetic[component].real;
    magnetic_imag[index] = magnetic[component].imag;
    current_real[index] = surface_current[component].real;
    current_imag[index] = surface_current[component].imag;
  }
}

template <class T> struct DeviceBuffer {
  T *data = nullptr;
  ~DeviceBuffer() {
    if (data != nullptr)
      cudaFree(data);
  }
  bool allocate(std::size_t count) {
    return cudaMalloc(reinterpret_cast<void **>(&data),
                      count * sizeof(T)) == cudaSuccess;
  }
};

void set_error(char *buffer, int length, const char *stage,
               cudaError_t status) {
  if (buffer == nullptr || length <= 0)
    return;
  std::snprintf(buffer, static_cast<std::size_t>(length), "%s: %s", stage,
                cudaGetErrorString(status));
}

} // namespace

DRD_EXPORT int gaussian_cuda_precision_run(
    int precision, long long point_count, const double *xyz,
    const double *position, const double *rotation, double taper_db,
    double angle_deg, int polarization, int far_field, double wave_number,
    double impedance, double target_power, const double *normal,
    const double *nodes, const double *weights, long long quadrature_count,
    int calculate_current, double *electric_real, double *electric_imag,
    double *magnetic_real, double *magnetic_imag, double *current_real,
    double *current_imag, double *electric_components_real,
    double *electric_components_imag, double *magnetic_components_real,
    double *magnetic_components_imag, double *current_components_real,
    double *current_components_imag, long long *electric_exponents,
    long long *magnetic_exponents, long long *current_exponents,
    double *parameter_components, long long *parameter_exponents,
    double *parameter_visible, double *timings, char *error_message,
    int error_length) {
  if (point_count < 1 || quadrature_count < 1 || xyz == nullptr ||
      position == nullptr || rotation == nullptr || normal == nullptr ||
      nodes == nullptr || weights == nullptr || electric_real == nullptr ||
      electric_imag == nullptr || magnetic_real == nullptr ||
      magnetic_imag == nullptr || current_real == nullptr ||
      current_imag == nullptr || electric_components_real == nullptr ||
      electric_components_imag == nullptr ||
      magnetic_components_real == nullptr ||
      magnetic_components_imag == nullptr ||
      current_components_real == nullptr ||
      current_components_imag == nullptr || electric_exponents == nullptr ||
      magnetic_exponents == nullptr || current_exponents == nullptr ||
      parameter_components == nullptr || parameter_exponents == nullptr ||
      parameter_visible == nullptr)
    return 1;
  if (precision != 0)
    return 2;
  cudaError_t status = cudaSetDevice(0);
  if (status != cudaSuccess) {
    set_error(error_message, error_length, "cudaSetDevice", status);
    return 3;
  }

  const std::size_t points = static_cast<std::size_t>(point_count);
  const std::size_t vector_size = points * 3;
  const std::size_t quadrature_size =
      static_cast<std::size_t>(quadrature_count);
  DeviceBuffer<double> device_xyz, device_position, device_rotation;
  DeviceBuffer<double> device_normal, device_nodes, device_weights;
  DeviceBuffer<double> device_electric_real, device_electric_imag;
  DeviceBuffer<double> device_magnetic_real, device_magnetic_imag;
  DeviceBuffer<double> device_current_real, device_current_imag;
  DeviceBuffer<double> device_electric_components_real;
  DeviceBuffer<double> device_electric_components_imag;
  DeviceBuffer<double> device_magnetic_components_real;
  DeviceBuffer<double> device_magnetic_components_imag;
  DeviceBuffer<double> device_current_components_real;
  DeviceBuffer<double> device_current_components_imag;
  DeviceBuffer<long long> device_electric_exponents;
  DeviceBuffer<long long> device_magnetic_exponents;
  DeviceBuffer<long long> device_current_exponents;
  DeviceBuffer<double> device_parameter_components;
  DeviceBuffer<long long> device_parameter_exponents;
  DeviceBuffer<double> device_parameter_visible;
  DeviceBuffer<int> device_invalid;
  if (!device_xyz.allocate(vector_size) ||
      !device_position.allocate(3) || !device_rotation.allocate(9) ||
      !device_normal.allocate(vector_size) ||
      !device_nodes.allocate(quadrature_size) ||
      !device_weights.allocate(quadrature_size) ||
      !device_electric_real.allocate(vector_size) ||
      !device_electric_imag.allocate(vector_size) ||
      !device_magnetic_real.allocate(vector_size) ||
      !device_magnetic_imag.allocate(vector_size) ||
      !device_current_real.allocate(vector_size) ||
      !device_current_imag.allocate(vector_size) ||
      !device_electric_components_real.allocate(4 * vector_size) ||
      !device_electric_components_imag.allocate(4 * vector_size) ||
      !device_magnetic_components_real.allocate(4 * vector_size) ||
      !device_magnetic_components_imag.allocate(4 * vector_size) ||
      !device_current_components_real.allocate(4 * vector_size) ||
      !device_current_components_imag.allocate(4 * vector_size) ||
      !device_electric_exponents.allocate(vector_size) ||
      !device_magnetic_exponents.allocate(vector_size) ||
      !device_current_exponents.allocate(vector_size) ||
      !device_parameter_components.allocate(12) ||
      !device_parameter_exponents.allocate(3) ||
      !device_parameter_visible.allocate(3) ||
      !device_invalid.allocate(1)) {
    set_error(error_message, error_length, "cudaMalloc",
              cudaGetLastError());
    return 4;
  }

#define COPY_DOUBLE_TO_DEVICE(destination, source, count)                       \
  if (status == cudaSuccess)                                                    \
    status = cudaMemcpy((destination), (source), (count) * sizeof(double),      \
                        cudaMemcpyHostToDevice)
  COPY_DOUBLE_TO_DEVICE(device_xyz.data, xyz, vector_size);
  COPY_DOUBLE_TO_DEVICE(device_position.data, position, 3);
  COPY_DOUBLE_TO_DEVICE(device_rotation.data, rotation, 9);
  COPY_DOUBLE_TO_DEVICE(device_normal.data, normal, vector_size);
  COPY_DOUBLE_TO_DEVICE(device_nodes.data, nodes, quadrature_size);
  COPY_DOUBLE_TO_DEVICE(device_weights.data, weights, quadrature_size);
#undef COPY_DOUBLE_TO_DEVICE
  if (status != cudaSuccess) {
    set_error(error_message, error_length, "cudaMemcpy host to device",
              status);
    return 5;
  }
  cudaMemset(device_electric_components_real.data, 0,
             4 * vector_size * sizeof(double));
  cudaMemset(device_electric_components_imag.data, 0,
             4 * vector_size * sizeof(double));
  cudaMemset(device_magnetic_components_real.data, 0,
             4 * vector_size * sizeof(double));
  cudaMemset(device_magnetic_components_imag.data, 0,
             4 * vector_size * sizeof(double));
  cudaMemset(device_current_components_real.data, 0,
             4 * vector_size * sizeof(double));
  cudaMemset(device_current_components_imag.data, 0,
             4 * vector_size * sizeof(double));
  cudaMemset(device_electric_exponents.data, 0,
             vector_size * sizeof(long long));
  cudaMemset(device_magnetic_exponents.data, 0,
             vector_size * sizeof(long long));
  cudaMemset(device_current_exponents.data, 0,
             vector_size * sizeof(long long));
  cudaMemset(device_parameter_components.data, 0, 12 * sizeof(double));
  cudaMemset(device_parameter_exponents.data, 0, 3 * sizeof(long long));
  cudaMemset(device_parameter_visible.data, 0, 3 * sizeof(double));
  cudaMemset(device_invalid.data, 0, sizeof(int));

  cudaEvent_t begin = nullptr;
  cudaEvent_t end = nullptr;
  cudaEventCreate(&begin);
  cudaEventCreate(&end);
  cudaEventRecord(begin);
  gaussian_compact_parameters<<<1, 1>>>(
      taper_db, angle_deg, wave_number, impedance, target_power,
      device_nodes.data, device_weights.data, quadrature_count,
      device_parameter_visible.data, device_parameter_components.data,
      device_parameter_exponents.data);
  const int threads = 128;
  const int blocks =
      static_cast<int>((point_count + threads - 1) / threads);
  gaussian_compact_field<<<blocks, threads>>>(
      device_xyz.data, point_count, device_position.data,
      device_rotation.data, polarization, far_field != 0, wave_number,
      impedance, device_normal.data, calculate_current != 0,
      device_parameter_visible.data, device_electric_real.data,
      device_electric_imag.data, device_magnetic_real.data,
      device_magnetic_imag.data, device_current_real.data,
      device_current_imag.data, device_invalid.data);
  status = cudaGetLastError();
  if (status == cudaSuccess)
    status = cudaEventRecord(end);
  if (status == cudaSuccess)
    status = cudaEventSynchronize(end);
  float milliseconds = 0.0f;
  if (status == cudaSuccess)
    status = cudaEventElapsedTime(&milliseconds, begin, end);
  cudaEventDestroy(begin);
  cudaEventDestroy(end);
  if (status != cudaSuccess) {
    set_error(error_message, error_length, "CUDA Gaussian kernel", status);
    return 6;
  }
  int invalid = 0;
  status = cudaMemcpy(&invalid, device_invalid.data, sizeof(int),
                      cudaMemcpyDeviceToHost);
  if (status != cudaSuccess) {
    set_error(error_message, error_length, "invalid-input flag copy",
              status);
    return 7;
  }
  if (invalid == 1)
    return 8;
  if (invalid == 2)
    return 10;

#define COPY_TO_HOST(destination, source, count, type)                          \
  if (status == cudaSuccess)                                                    \
    status = cudaMemcpy((destination), (source), (count) * sizeof(type),        \
                        cudaMemcpyDeviceToHost)
  COPY_TO_HOST(electric_real, device_electric_real.data, vector_size, double);
  COPY_TO_HOST(electric_imag, device_electric_imag.data, vector_size, double);
  COPY_TO_HOST(magnetic_real, device_magnetic_real.data, vector_size, double);
  COPY_TO_HOST(magnetic_imag, device_magnetic_imag.data, vector_size, double);
  COPY_TO_HOST(current_real, device_current_real.data, vector_size, double);
  COPY_TO_HOST(current_imag, device_current_imag.data, vector_size, double);
  COPY_TO_HOST(electric_components_real,
               device_electric_components_real.data, 4 * vector_size, double);
  COPY_TO_HOST(electric_components_imag,
               device_electric_components_imag.data, 4 * vector_size, double);
  COPY_TO_HOST(magnetic_components_real,
               device_magnetic_components_real.data, 4 * vector_size, double);
  COPY_TO_HOST(magnetic_components_imag,
               device_magnetic_components_imag.data, 4 * vector_size, double);
  COPY_TO_HOST(current_components_real,
               device_current_components_real.data, 4 * vector_size, double);
  COPY_TO_HOST(current_components_imag,
               device_current_components_imag.data, 4 * vector_size, double);
  COPY_TO_HOST(electric_exponents, device_electric_exponents.data,
               vector_size, long long);
  COPY_TO_HOST(magnetic_exponents, device_magnetic_exponents.data,
               vector_size, long long);
  COPY_TO_HOST(current_exponents, device_current_exponents.data,
               vector_size, long long);
  COPY_TO_HOST(parameter_components, device_parameter_components.data,
               12, double);
  COPY_TO_HOST(parameter_exponents, device_parameter_exponents.data,
               3, long long);
  COPY_TO_HOST(parameter_visible, device_parameter_visible.data, 3, double);
#undef COPY_TO_HOST
  if (status != cudaSuccess) {
    set_error(error_message, error_length, "cudaMemcpy device to host",
              status);
    return 9;
  }
  if (timings != nullptr) {
    timings[0] = static_cast<double>(milliseconds) * 1e-3;
    timings[1] = static_cast<double>(point_count);
  }
  return 0;
}
#include "../+backends/+cuda/gaussian_precise_cuda_driver.cuh"
