#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>

#if defined(_WIN32)
#define DRD_EXPORT extern "C" __declspec(dllexport)
#else
#define DRD_EXPORT extern "C"
#endif

namespace {

struct DeviceScaledComplex {
  double real;
  double imag;
  long long exponent;
};

__device__ DeviceScaledComplex scaled_normalize(
    double real, double imag, long long exponent) {
  const double magnitude = hypot(real, imag);
  if (magnitude == 0.0)
    return {0.0, 0.0, 0};
  int shift = 0;
  frexp(magnitude, &shift);
  return {ldexp(real, -shift), ldexp(imag, -shift), exponent + shift};
}

__device__ DeviceScaledComplex scaled_from_double(double real, double imag) {
  return scaled_normalize(real, imag, 0);
}

__device__ DeviceScaledComplex scaled_add(DeviceScaledComplex first,
                                           DeviceScaledComplex second) {
  if (first.real == 0.0 && first.imag == 0.0)
    return second;
  if (second.real == 0.0 && second.imag == 0.0)
    return first;
  if (first.exponent < second.exponent) {
    const DeviceScaledComplex temporary = first;
    first = second;
    second = temporary;
  }
  const long long difference = first.exponent - second.exponent;
  if (difference > 1074)
    return first;
  const double alignment = ldexp(1.0, -static_cast<int>(difference));
  return scaled_normalize(first.real + second.real * alignment,
                          first.imag + second.imag * alignment,
                          first.exponent);
}

__device__ DeviceScaledComplex scaled_multiply(DeviceScaledComplex first,
                                                DeviceScaledComplex second) {
  if ((first.real == 0.0 && first.imag == 0.0) ||
      (second.real == 0.0 && second.imag == 0.0))
    return {0.0, 0.0, 0};
  return scaled_normalize(first.real * second.real - first.imag * second.imag,
                          first.real * second.imag + first.imag * second.real,
                          first.exponent + second.exponent);
}

__device__ void two_sum(double first, double second, double &sum,
                        double &error) {
  sum = first + second;
  const double second_virtual = sum - first;
  const double first_virtual = sum - second_virtual;
  error = (first - first_virtual) + (second - second_virtual);
}

__device__ void two_product(double first, double second, double &product,
                            double &error) {
  product = first * second;
  error = fma(first, second, -product);
}

template <int LimbCount> struct DeviceExpansion {
  double limb[LimbCount];

  __device__ void clear() {
#pragma unroll
    for (int index = 0; index < LimbCount; ++index)
      limb[index] = 0.0;
  }

  __device__ void add_term(double term) {
#pragma unroll
    for (int index = 0; index < LimbCount; ++index) {
      double leading = 0.0;
      double residual = 0.0;
      two_sum(limb[index], term, leading, residual);
      limb[index] = leading;
      term = residual;
    }
  }

  __device__ void distill() {
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
#pragma unroll
      for (int index = 0; index < LimbCount - 1; ++index) {
        double leading = 0.0;
        double trailing = 0.0;
        two_sum(limb[index], limb[index + 1], leading, trailing);
        limb[index] = leading;
        limb[index + 1] = trailing;
      }
    }
  }
};

template <int LimbCount>
__device__ void expansion_complex_product(
    double value_real, double value_imag, double coefficient_real,
    double coefficient_imag, DeviceExpansion<LimbCount> &real_result,
    DeviceExpansion<LimbCount> &imag_result) {
  double first = 0.0, first_error = 0.0;
  double second = 0.0, second_error = 0.0;
  double leading = 0.0, addition_error = 0.0;
  two_product(value_real, coefficient_real, first, first_error);
  two_product(value_imag, coefficient_imag, second, second_error);
  two_sum(first, -second, leading, addition_error);
  real_result.add_term(leading);
  real_result.add_term(addition_error);
  real_result.add_term(first_error);
  real_result.add_term(-second_error);

  two_product(value_real, coefficient_imag, first, first_error);
  two_product(value_imag, coefficient_real, second, second_error);
  two_sum(first, second, leading, addition_error);
  imag_result.add_term(leading);
  imag_result.add_term(addition_error);
  imag_result.add_term(first_error);
  imag_result.add_term(second_error);
}

template <int Precision>
__global__ void combine_kernel(
    const double *value_real, const double *value_imag,
    const double *coefficient_real, const double *coefficient_imag,
    std::int64_t output_count, int item_count, double *output_real,
    double *output_imag, double *real_components, double *imag_components,
    std::int64_t *exponent) {
  const std::int64_t output_index =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (output_index >= output_count)
    return;

  if constexpr (Precision == 0) {
    double real_sum = 0.0;
    double imag_sum = 0.0;
    for (int item = 0; item < item_count; ++item) {
      const std::int64_t index = output_index + output_count * item;
      real_sum += value_real[index] * coefficient_real[item] -
                  value_imag[index] * coefficient_imag[item];
      imag_sum += value_real[index] * coefficient_imag[item] +
                  value_imag[index] * coefficient_real[item];
    }
    output_real[output_index] = real_sum;
    output_imag[output_index] = imag_sum;
    real_components[output_index] = real_sum;
    imag_components[output_index] = imag_sum;
    exponent[output_index] = 0;
  } else if constexpr (Precision == 1) {
    DeviceScaledComplex sum{0.0, 0.0, 0};
    for (int item = 0; item < item_count; ++item) {
      const std::int64_t index = output_index + output_count * item;
      const DeviceScaledComplex value =
          scaled_from_double(value_real[index], value_imag[index]);
      const DeviceScaledComplex coefficient = scaled_from_double(
          coefficient_real[item], coefficient_imag[item]);
      sum = scaled_add(sum, scaled_multiply(value, coefficient));
    }
    output_real[output_index] = ldexp(sum.real, static_cast<int>(sum.exponent));
    output_imag[output_index] = ldexp(sum.imag, static_cast<int>(sum.exponent));
    real_components[output_index] = sum.real;
    imag_components[output_index] = sum.imag;
    exponent[output_index] = sum.exponent;
  } else {
    DeviceExpansion<Precision> real_sum;
    DeviceExpansion<Precision> imag_sum;
    real_sum.clear();
    imag_sum.clear();
    for (int item = 0; item < item_count; ++item) {
      const std::int64_t index = output_index + output_count * item;
      expansion_complex_product(
          value_real[index], value_imag[index], coefficient_real[item],
          coefficient_imag[item], real_sum, imag_sum);
    }
    real_sum.distill();
    imag_sum.distill();
    double real_value = 0.0;
    double imag_value = 0.0;
#pragma unroll
    for (int limb = 0; limb < Precision; ++limb) {
      real_value += real_sum.limb[limb];
      imag_value += imag_sum.limb[limb];
      real_components[output_index + output_count * limb] =
          real_sum.limb[limb];
      imag_components[output_index + output_count * limb] =
          imag_sum.limb[limb];
    }
    output_real[output_index] = real_value;
    output_imag[output_index] = imag_value;
    exponent[output_index] = 0;
  }
}

template <class T> struct DeviceBuffer {
  T *data = nullptr;
  ~DeviceBuffer() {
    if (data != nullptr)
      cudaFree(data);
  }
  bool allocate(std::size_t count) {
    return cudaMalloc(reinterpret_cast<void **>(&data), count * sizeof(T)) ==
           cudaSuccess;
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

DRD_EXPORT int field_combine_cuda_run(
    int precision, std::int64_t output_count, int item_count,
    const double *value_real, const double *value_imag,
    const double *coefficient_real, const double *coefficient_imag,
    double *output_real, double *output_imag, double *real_components,
    double *imag_components, std::int64_t *exponent, double *timings,
    char *error_message, int error_length) {
  if (output_count < 1 || item_count < 1 || value_real == nullptr ||
      value_imag == nullptr || coefficient_real == nullptr ||
      coefficient_imag == nullptr || output_real == nullptr ||
      output_imag == nullptr || real_components == nullptr ||
      imag_components == nullptr || exponent == nullptr)
    return 1;
  cudaError_t status = cudaSetDevice(0);
  if (status != cudaSuccess) {
    set_error(error_message, error_length, "cudaSetDevice", status);
    return 2;
  }
  const std::size_t value_count =
      static_cast<std::size_t>(output_count) * item_count;
  const std::size_t output_size = static_cast<std::size_t>(output_count);
  DeviceBuffer<double> device_value_real, device_value_imag;
  DeviceBuffer<double> device_coefficient_real, device_coefficient_imag;
  DeviceBuffer<double> device_output_real, device_output_imag;
  DeviceBuffer<double> device_real_components, device_imag_components;
  DeviceBuffer<std::int64_t> device_exponent;
  if (!device_value_real.allocate(value_count) ||
      !device_value_imag.allocate(value_count) ||
      !device_coefficient_real.allocate(item_count) ||
      !device_coefficient_imag.allocate(item_count) ||
      !device_output_real.allocate(output_size) ||
      !device_output_imag.allocate(output_size) ||
      !device_real_components.allocate(4 * output_size) ||
      !device_imag_components.allocate(4 * output_size) ||
      !device_exponent.allocate(output_size)) {
    set_error(error_message, error_length, "cudaMalloc", cudaGetLastError());
    return 3;
  }
  status = cudaMemcpy(device_value_real.data, value_real,
                      value_count * sizeof(double), cudaMemcpyHostToDevice);
  status = status == cudaSuccess
               ? cudaMemcpy(device_value_imag.data, value_imag,
                            value_count * sizeof(double), cudaMemcpyHostToDevice)
               : status;
  status = status == cudaSuccess
               ? cudaMemcpy(device_coefficient_real.data, coefficient_real,
                            item_count * sizeof(double), cudaMemcpyHostToDevice)
               : status;
  status = status == cudaSuccess
               ? cudaMemcpy(device_coefficient_imag.data, coefficient_imag,
                            item_count * sizeof(double), cudaMemcpyHostToDevice)
               : status;
  if (status != cudaSuccess) {
    set_error(error_message, error_length, "cudaMemcpy host to device", status);
    return 4;
  }
  cudaMemset(device_real_components.data, 0, 4 * output_size * sizeof(double));
  cudaMemset(device_imag_components.data, 0, 4 * output_size * sizeof(double));
  cudaEvent_t begin = nullptr, end = nullptr;
  cudaEventCreate(&begin);
  cudaEventCreate(&end);
  cudaEventRecord(begin);
  const int threads = 256;
  const int blocks = static_cast<int>((output_count + threads - 1) / threads);
  if (precision == 0)
    combine_kernel<0><<<blocks, threads>>>(
        device_value_real.data, device_value_imag.data,
        device_coefficient_real.data, device_coefficient_imag.data,
        output_count, item_count, device_output_real.data,
        device_output_imag.data, device_real_components.data,
        device_imag_components.data, device_exponent.data);
  else if (precision == 1)
    combine_kernel<1><<<blocks, threads>>>(
        device_value_real.data, device_value_imag.data,
        device_coefficient_real.data, device_coefficient_imag.data,
        output_count, item_count, device_output_real.data,
        device_output_imag.data, device_real_components.data,
        device_imag_components.data, device_exponent.data);
  else if (precision == 2)
    combine_kernel<2><<<blocks, threads>>>(
        device_value_real.data, device_value_imag.data,
        device_coefficient_real.data, device_coefficient_imag.data,
        output_count, item_count, device_output_real.data,
        device_output_imag.data, device_real_components.data,
        device_imag_components.data, device_exponent.data);
  else if (precision == 4)
    combine_kernel<4><<<blocks, threads>>>(
        device_value_real.data, device_value_imag.data,
        device_coefficient_real.data, device_coefficient_imag.data,
        output_count, item_count, device_output_real.data,
        device_output_imag.data, device_real_components.data,
        device_imag_components.data, device_exponent.data);
  else
    return 5;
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
    set_error(error_message, error_length, "CUDA field-combine kernel", status);
    return 6;
  }
  status = cudaMemcpy(output_real, device_output_real.data,
                      output_size * sizeof(double), cudaMemcpyDeviceToHost);
  status = status == cudaSuccess
               ? cudaMemcpy(output_imag, device_output_imag.data,
                            output_size * sizeof(double), cudaMemcpyDeviceToHost)
               : status;
  status = status == cudaSuccess
               ? cudaMemcpy(real_components, device_real_components.data,
                            4 * output_size * sizeof(double),
                            cudaMemcpyDeviceToHost)
               : status;
  status = status == cudaSuccess
               ? cudaMemcpy(imag_components, device_imag_components.data,
                            4 * output_size * sizeof(double),
                            cudaMemcpyDeviceToHost)
               : status;
  status = status == cudaSuccess
               ? cudaMemcpy(exponent, device_exponent.data,
                            output_size * sizeof(std::int64_t),
                            cudaMemcpyDeviceToHost)
               : status;
  if (status != cudaSuccess) {
    set_error(error_message, error_length, "cudaMemcpy device to host", status);
    return 7;
  }
  if (timings != nullptr) {
    timings[0] = static_cast<double>(milliseconds) * 1e-3;
    timings[1] = static_cast<double>(output_count);
    timings[2] = static_cast<double>(item_count);
  }
  return 0;
}
