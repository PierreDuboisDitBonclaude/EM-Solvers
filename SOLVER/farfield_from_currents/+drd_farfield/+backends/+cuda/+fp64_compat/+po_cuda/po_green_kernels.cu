#include <math.h>

__device__ __forceinline__ void complex_multiply_accumulate(
    const double left_real,
    const double left_imag,
    const double right_real,
    const double right_imag,
    double *sum_real,
    double *sum_imag)
{
    *sum_real += left_real * right_real -
        left_imag * right_imag;
    *sum_imag += left_real * right_imag +
        left_imag * right_real;
}

__device__ __forceinline__ void accumulate_green_source(
    const double observation_x,
    const double observation_y,
    const double observation_z,
    const double source_x,
    const double source_y,
    const double source_z,
    const double current_x_real,
    const double current_x_imag,
    const double current_y_real,
    const double current_y_imag,
    const double current_z_real,
    const double current_z_imag,
    const double wave_number,
    double *field_x_real,
    double *field_x_imag,
    double *field_y_real,
    double *field_y_imag,
    double *field_z_real,
    double *field_z_imag)
{
    const double delta_x = observation_x - source_x;
    const double delta_y = observation_y - source_y;
    const double delta_z = observation_z - source_z;
    const double distance_squared =
        delta_x * delta_x +
        delta_y * delta_y +
        delta_z * delta_z;
    const double inverse_distance = 1.0 / sqrt(distance_squared);
    const double distance = distance_squared * inverse_distance;
    const double direction_x = delta_x * inverse_distance;
    const double direction_y = delta_y * inverse_distance;
    const double direction_z = delta_z * inverse_distance;
    const double phase = wave_number * distance;
    double sine_value;
    double cosine_value;
    sincos(phase, &sine_value, &cosine_value);

    const double inverse_four_pi_distance_squared =
        0.079577471545947667884441881686257181 *
        inverse_distance * inverse_distance;
    const double g1_real = -(
        cosine_value + phase * sine_value) *
        inverse_four_pi_distance_squared;
    const double g1_imag = -(
        phase * cosine_value - sine_value) *
        inverse_four_pi_distance_squared;

    const double gradient_x_real = g1_real * direction_x;
    const double gradient_x_imag = g1_imag * direction_x;
    const double gradient_y_real = g1_real * direction_y;
    const double gradient_y_imag = g1_imag * direction_y;
    const double gradient_z_real = g1_real * direction_z;
    const double gradient_z_imag = g1_imag * direction_z;

    complex_multiply_accumulate(
        gradient_y_real, gradient_y_imag,
        current_z_real, current_z_imag,
        field_x_real, field_x_imag);
    complex_multiply_accumulate(
        -gradient_z_real, -gradient_z_imag,
        current_y_real, current_y_imag,
        field_x_real, field_x_imag);
    complex_multiply_accumulate(
        gradient_z_real, gradient_z_imag,
        current_x_real, current_x_imag,
        field_y_real, field_y_imag);
    complex_multiply_accumulate(
        -gradient_x_real, -gradient_x_imag,
        current_z_real, current_z_imag,
        field_y_real, field_y_imag);
    complex_multiply_accumulate(
        gradient_x_real, gradient_x_imag,
        current_y_real, current_y_imag,
        field_z_real, field_z_imag);
    complex_multiply_accumulate(
        -gradient_y_real, -gradient_y_imag,
        current_x_real, current_x_imag,
        field_z_real, field_z_imag);
}

extern "C" __global__ void po_green_direct_f64(
    const double *observation_x,
    const double *observation_y,
    const double *observation_z,
    const double *source_x,
    const double *source_y,
    const double *source_z,
    const double *current_x_real,
    const double *current_x_imag,
    const double *current_y_real,
    const double *current_y_imag,
    const double *current_z_real,
    const double *current_z_imag,
    const double wave_number,
    const int source_count,
    const int observation_count,
    double *field_x_real,
    double *field_x_imag,
    double *field_y_real,
    double *field_y_imag,
    double *field_z_real,
    double *field_z_imag)
{
    const int observation_index =
        blockIdx.x * blockDim.x + threadIdx.x;
    if (observation_index >= observation_count) {
        return;
    }

    double sum_x_real = 0.0;
    double sum_x_imag = 0.0;
    double sum_y_real = 0.0;
    double sum_y_imag = 0.0;
    double sum_z_real = 0.0;
    double sum_z_imag = 0.0;
    const double x = observation_x[observation_index];
    const double y = observation_y[observation_index];
    const double z = observation_z[observation_index];

    for (int source_index = 0;
            source_index < source_count;
            ++source_index) {
        accumulate_green_source(
            x, y, z,
            source_x[source_index],
            source_y[source_index],
            source_z[source_index],
            current_x_real[source_index],
            current_x_imag[source_index],
            current_y_real[source_index],
            current_y_imag[source_index],
            current_z_real[source_index],
            current_z_imag[source_index],
            wave_number,
            &sum_x_real, &sum_x_imag,
            &sum_y_real, &sum_y_imag,
            &sum_z_real, &sum_z_imag);
    }

    field_x_real[observation_index] = sum_x_real;
    field_x_imag[observation_index] = sum_x_imag;
    field_y_real[observation_index] = sum_y_real;
    field_y_imag[observation_index] = sum_y_imag;
    field_z_real[observation_index] = sum_z_real;
    field_z_imag[observation_index] = sum_z_imag;
}

__device__ __forceinline__ void complex_product(
    const double left_real,
    const double left_imag,
    const double right_real,
    const double right_imag,
    double *result_real,
    double *result_imag)
{
    *result_real = left_real * right_real - left_imag * right_imag;
    *result_imag = left_real * right_imag + left_imag * right_real;
}

__device__ __forceinline__ void accumulate_electric_component(
    const double direction,
    const double current_real,
    const double current_imag,
    const double radial_current_real,
    const double radial_current_imag,
    const double g_real,
    const double g_imag,
    const double g2_real,
    const double g2_imag,
    const double radial_derivative_real,
    const double radial_derivative_imag,
    const double inverse_wave_number_squared,
    double *sum_real,
    double *sum_imag)
{
    const double radial_real = direction * radial_current_real;
    const double radial_imag = direction * radial_current_imag;
    const double transverse_real = current_real - radial_real;
    const double transverse_imag = current_imag - radial_imag;
    double hessian_real;
    double hessian_imag;
    double product_real;
    double product_imag;
    complex_product(
        g2_real, g2_imag,
        radial_real, radial_imag,
        &hessian_real, &hessian_imag);
    complex_product(
        radial_derivative_real, radial_derivative_imag,
        transverse_real, transverse_imag,
        &product_real, &product_imag);
    hessian_real += product_real;
    hessian_imag += product_imag;
    complex_product(
        g_real, g_imag,
        current_real, current_imag,
        &product_real, &product_imag);
    *sum_real += product_real +
        inverse_wave_number_squared * hessian_real;
    *sum_imag += product_imag +
        inverse_wave_number_squared * hessian_imag;
}

extern "C" __global__ void po_green_electric_f64(
    const double *observation_x,
    const double *observation_y,
    const double *observation_z,
    const double *source_x,
    const double *source_y,
    const double *source_z,
    const double *current_x_real,
    const double *current_x_imag,
    const double *current_y_real,
    const double *current_y_imag,
    const double *current_z_real,
    const double *current_z_imag,
    const double wave_number,
    const double omega_mu,
    const int source_count,
    const int observation_count,
    double *field_x_real,
    double *field_x_imag,
    double *field_y_real,
    double *field_y_imag,
    double *field_z_real,
    double *field_z_imag)
{
    const int observation_index =
        blockIdx.x * blockDim.x + threadIdx.x;
    if (observation_index >= observation_count) {
        return;
    }
    const double x = observation_x[observation_index];
    const double y = observation_y[observation_index];
    const double z = observation_z[observation_index];
    const double inverse_k_squared = 1.0 / (wave_number * wave_number);
    double sum_real[3] = {0.0, 0.0, 0.0};
    double sum_imag[3] = {0.0, 0.0, 0.0};

    for (int source_index = 0;
            source_index < source_count;
            ++source_index) {
        const double dx = x - source_x[source_index];
        const double dy = y - source_y[source_index];
        const double dz = z - source_z[source_index];
        const double r2 = dx * dx + dy * dy + dz * dz;
        const double inverse_r = 1.0 / sqrt(r2);
        const double r = r2 * inverse_r;
        const double direction[3] = {
            dx * inverse_r, dy * inverse_r, dz * inverse_r};
        const double phase = wave_number * r;
        double sine_value;
        double cosine_value;
        sincos(phase, &sine_value, &cosine_value);
        const double inverse_four_pi =
            0.079577471545947667884441881686257181;
        const double phase_real = inverse_four_pi * cosine_value;
        const double phase_imag = -inverse_four_pi * sine_value;
        const double g_real = phase_real * inverse_r;
        const double g_imag = phase_imag * inverse_r;
        const double g1_scale = inverse_r * inverse_r;
        const double g1_real = -(
            cosine_value + phase * sine_value) *
            inverse_four_pi * g1_scale;
        const double g1_imag = -(
            phase * cosine_value - sine_value) *
            inverse_four_pi * g1_scale;
        const double radial_derivative_real = g1_real * inverse_r;
        const double radial_derivative_imag = g1_imag * inverse_r;
        const double g2_polynomial = 2.0 - phase * phase;
        const double g2_scale = inverse_four_pi *
            inverse_r * inverse_r * inverse_r;
        const double g2_real = (
            g2_polynomial * cosine_value +
            2.0 * phase * sine_value) * g2_scale;
        const double g2_imag = (
            2.0 * phase * cosine_value -
            g2_polynomial * sine_value) * g2_scale;
        const double current_real[3] = {
            current_x_real[source_index],
            current_y_real[source_index],
            current_z_real[source_index]};
        const double current_imag[3] = {
            current_x_imag[source_index],
            current_y_imag[source_index],
            current_z_imag[source_index]};
        double radial_current_real = 0.0;
        double radial_current_imag = 0.0;
        for (int component = 0; component < 3; ++component) {
            radial_current_real += direction[component] *
                current_real[component];
            radial_current_imag += direction[component] *
                current_imag[component];
        }
        for (int component = 0; component < 3; ++component) {
            accumulate_electric_component(
                direction[component],
                current_real[component], current_imag[component],
                radial_current_real, radial_current_imag,
                g_real, g_imag, g2_real, g2_imag,
                radial_derivative_real, radial_derivative_imag,
                inverse_k_squared,
                &sum_real[component], &sum_imag[component]);
        }
    }

    field_x_real[observation_index] = omega_mu * sum_imag[0];
    field_x_imag[observation_index] = -omega_mu * sum_real[0];
    field_y_real[observation_index] = omega_mu * sum_imag[1];
    field_y_imag[observation_index] = -omega_mu * sum_real[1];
    field_z_real[observation_index] = omega_mu * sum_imag[2];
    field_z_imag[observation_index] = -omega_mu * sum_real[2];
}

__device__ __forceinline__ void complex_multiply_accumulate_f32(
    const float left_real,
    const float left_imag,
    const float right_real,
    const float right_imag,
    float *sum_real,
    float *sum_imag)
{
    *sum_real += left_real * right_real -
        left_imag * right_imag;
    *sum_imag += left_real * right_imag +
        left_imag * right_real;
}

extern "C" __global__ void po_green_mixed_tiles_f64(
    const double *observation_x,
    const double *observation_y,
    const double *observation_z,
    const double *source_x,
    const double *source_y,
    const double *source_z,
    const double *current_x_real,
    const double *current_x_imag,
    const double *current_y_real,
    const double *current_y_imag,
    const double *current_z_real,
    const double *current_z_imag,
    const double wave_number,
    const int source_count,
    const int observation_count,
    double *field_x_real,
    double *field_x_imag,
    double *field_y_real,
    double *field_y_imag,
    double *field_z_real,
    double *field_z_imag)
{
    const int observation_index =
        blockIdx.x * blockDim.x + threadIdx.x;
    if (observation_index >= observation_count) {
        return;
    }

    const double x = observation_x[observation_index];
    const double y = observation_y[observation_index];
    const double z = observation_z[observation_index];
    double sum_x_real = 0.0;
    double sum_x_imag = 0.0;
    double sum_y_real = 0.0;
    double sum_y_imag = 0.0;
    double sum_z_real = 0.0;
    double sum_z_imag = 0.0;
    constexpr int source_tile_size = 64;

    for (int tile_start = 0;
            tile_start < source_count;
            tile_start += source_tile_size) {
        const int tile_count =
            min(source_tile_size, source_count - tile_start);
        const double reference_dx = x - source_x[tile_start];
        const double reference_dy = y - source_y[tile_start];
        const double reference_dz = z - source_z[tile_start];
        const double reference_distance = sqrt(
            reference_dx * reference_dx +
            reference_dy * reference_dy +
            reference_dz * reference_dz);
        const double reference_phase =
            wave_number * reference_distance;
        double reference_sine;
        double reference_cosine;
        sincos(
            reference_phase,
            &reference_sine,
            &reference_cosine);

        float tile_x_real = 0.0f;
        float tile_x_imag = 0.0f;
        float tile_y_real = 0.0f;
        float tile_y_imag = 0.0f;
        float tile_z_real = 0.0f;
        float tile_z_imag = 0.0f;

        for (int tile_index = 0;
                tile_index < tile_count;
                ++tile_index) {
            const int source_index = tile_start + tile_index;
            const double delta_x = x - source_x[source_index];
            const double delta_y = y - source_y[source_index];
            const double delta_z = z - source_z[source_index];
            const double distance_squared =
                delta_x * delta_x +
                delta_y * delta_y +
                delta_z * delta_z;
            const double inverse_distance =
                1.0 / sqrt(distance_squared);
            const double distance =
                distance_squared * inverse_distance;
            const float direction_x =
                static_cast<float>(delta_x * inverse_distance);
            const float direction_y =
                static_cast<float>(delta_y * inverse_distance);
            const float direction_z =
                static_cast<float>(delta_z * inverse_distance);
            const float phase =
                static_cast<float>(wave_number * distance);
            const float residual_phase = static_cast<float>(
                wave_number * (distance - reference_distance));
            float residual_sine;
            float residual_cosine;
            sincosf(
                residual_phase,
                &residual_sine,
                &residual_cosine);

            const float inverse_four_pi_distance_squared =
                0.079577471545947667884441881686257181f *
                static_cast<float>(
                    inverse_distance * inverse_distance);
            const float g1_real = -(
                residual_cosine + phase * residual_sine) *
                inverse_four_pi_distance_squared;
            const float g1_imag = -(
                phase * residual_cosine - residual_sine) *
                inverse_four_pi_distance_squared;
            const float gradient_x_real = g1_real * direction_x;
            const float gradient_x_imag = g1_imag * direction_x;
            const float gradient_y_real = g1_real * direction_y;
            const float gradient_y_imag = g1_imag * direction_y;
            const float gradient_z_real = g1_real * direction_z;
            const float gradient_z_imag = g1_imag * direction_z;
            const float jx_real =
                static_cast<float>(current_x_real[source_index]);
            const float jx_imag =
                static_cast<float>(current_x_imag[source_index]);
            const float jy_real =
                static_cast<float>(current_y_real[source_index]);
            const float jy_imag =
                static_cast<float>(current_y_imag[source_index]);
            const float jz_real =
                static_cast<float>(current_z_real[source_index]);
            const float jz_imag =
                static_cast<float>(current_z_imag[source_index]);

            complex_multiply_accumulate_f32(
                gradient_y_real, gradient_y_imag,
                jz_real, jz_imag,
                &tile_x_real, &tile_x_imag);
            complex_multiply_accumulate_f32(
                -gradient_z_real, -gradient_z_imag,
                jy_real, jy_imag,
                &tile_x_real, &tile_x_imag);
            complex_multiply_accumulate_f32(
                gradient_z_real, gradient_z_imag,
                jx_real, jx_imag,
                &tile_y_real, &tile_y_imag);
            complex_multiply_accumulate_f32(
                -gradient_x_real, -gradient_x_imag,
                jz_real, jz_imag,
                &tile_y_real, &tile_y_imag);
            complex_multiply_accumulate_f32(
                gradient_x_real, gradient_x_imag,
                jy_real, jy_imag,
                &tile_z_real, &tile_z_imag);
            complex_multiply_accumulate_f32(
                -gradient_y_real, -gradient_y_imag,
                jx_real, jx_imag,
                &tile_z_real, &tile_z_imag);
        }

        sum_x_real += reference_cosine * tile_x_real +
            reference_sine * tile_x_imag;
        sum_x_imag += reference_cosine * tile_x_imag -
            reference_sine * tile_x_real;
        sum_y_real += reference_cosine * tile_y_real +
            reference_sine * tile_y_imag;
        sum_y_imag += reference_cosine * tile_y_imag -
            reference_sine * tile_y_real;
        sum_z_real += reference_cosine * tile_z_real +
            reference_sine * tile_z_imag;
        sum_z_imag += reference_cosine * tile_z_imag -
            reference_sine * tile_z_real;
    }

    field_x_real[observation_index] = sum_x_real;
    field_x_imag[observation_index] = sum_x_imag;
    field_y_real[observation_index] = sum_y_real;
    field_y_imag[observation_index] = sum_y_imag;
    field_z_real[observation_index] = sum_z_real;
    field_z_imag[observation_index] = sum_z_imag;
}

extern "C" __global__ void po_green_electric_mixed_tiles_f64(
    const double *observation_x,
    const double *observation_y,
    const double *observation_z,
    const double *source_x,
    const double *source_y,
    const double *source_z,
    const double *current_x_real,
    const double *current_x_imag,
    const double *current_y_real,
    const double *current_y_imag,
    const double *current_z_real,
    const double *current_z_imag,
    const double wave_number,
    const double omega_mu,
    const int source_count,
    const int observation_count,
    double *field_x_real,
    double *field_x_imag,
    double *field_y_real,
    double *field_y_imag,
    double *field_z_real,
    double *field_z_imag)
{
    const int observation_index =
        blockIdx.x * blockDim.x + threadIdx.x;
    if (observation_index >= observation_count) {
        return;
    }
    const double x = observation_x[observation_index];
    const double y = observation_y[observation_index];
    const double z = observation_z[observation_index];
    const float inverse_k_squared = static_cast<float>(
        1.0 / (wave_number * wave_number));
    double total_real[3] = {0.0, 0.0, 0.0};
    double total_imag[3] = {0.0, 0.0, 0.0};
    constexpr int source_tile_size = 64;

    for (int tile_start = 0;
            tile_start < source_count;
            tile_start += source_tile_size) {
        const int tile_count =
            min(source_tile_size, source_count - tile_start);
        const double reference_dx = x - source_x[tile_start];
        const double reference_dy = y - source_y[tile_start];
        const double reference_dz = z - source_z[tile_start];
        const double reference_distance = sqrt(
            reference_dx * reference_dx +
            reference_dy * reference_dy +
            reference_dz * reference_dz);
        double reference_sine;
        double reference_cosine;
        sincos(wave_number * reference_distance,
            &reference_sine, &reference_cosine);
        float tile_real[3] = {0.0f, 0.0f, 0.0f};
        float tile_imag[3] = {0.0f, 0.0f, 0.0f};

        for (int tile_index = 0;
                tile_index < tile_count;
                ++tile_index) {
            const int source_index = tile_start + tile_index;
            const double dx = x - source_x[source_index];
            const double dy = y - source_y[source_index];
            const double dz = z - source_z[source_index];
            const double r2 = dx * dx + dy * dy + dz * dz;
            const double inverse_r_double = 1.0 / sqrt(r2);
            const double r = r2 * inverse_r_double;
            const float inverse_r = static_cast<float>(inverse_r_double);
            const float direction[3] = {
                static_cast<float>(dx * inverse_r_double),
                static_cast<float>(dy * inverse_r_double),
                static_cast<float>(dz * inverse_r_double)};
            const float phase = static_cast<float>(wave_number * r);
            const float residual_phase = static_cast<float>(
                wave_number * (r - reference_distance));
            float sine_value;
            float cosine_value;
            sincosf(residual_phase, &sine_value, &cosine_value);
            const float inverse_four_pi =
                0.079577471545947667884441881686257181f;
            const float g_real =
                inverse_four_pi * cosine_value * inverse_r;
            const float g_imag =
                -inverse_four_pi * sine_value * inverse_r;
            const float g1_scale = inverse_four_pi *
                inverse_r * inverse_r;
            const float g1_real = -(
                cosine_value + phase * sine_value) * g1_scale;
            const float g1_imag = -(
                phase * cosine_value - sine_value) * g1_scale;
            const float radial_derivative_real = g1_real * inverse_r;
            const float radial_derivative_imag = g1_imag * inverse_r;
            const float g2_polynomial = 2.0f - phase * phase;
            const float g2_scale = inverse_four_pi *
                inverse_r * inverse_r * inverse_r;
            const float g2_real = (
                g2_polynomial * cosine_value +
                2.0f * phase * sine_value) * g2_scale;
            const float g2_imag = (
                2.0f * phase * cosine_value -
                g2_polynomial * sine_value) * g2_scale;
            const float current_real[3] = {
                static_cast<float>(current_x_real[source_index]),
                static_cast<float>(current_y_real[source_index]),
                static_cast<float>(current_z_real[source_index])};
            const float current_imag[3] = {
                static_cast<float>(current_x_imag[source_index]),
                static_cast<float>(current_y_imag[source_index]),
                static_cast<float>(current_z_imag[source_index])};
            float radial_current_real = 0.0f;
            float radial_current_imag = 0.0f;
            for (int component = 0; component < 3; ++component) {
                radial_current_real += direction[component] *
                    current_real[component];
                radial_current_imag += direction[component] *
                    current_imag[component];
            }
            for (int component = 0; component < 3; ++component) {
                const float radial_real =
                    direction[component] * radial_current_real;
                const float radial_imag =
                    direction[component] * radial_current_imag;
                const float transverse_real =
                    current_real[component] - radial_real;
                const float transverse_imag =
                    current_imag[component] - radial_imag;
                float hessian_real =
                    g2_real * radial_real - g2_imag * radial_imag;
                float hessian_imag =
                    g2_real * radial_imag + g2_imag * radial_real;
                hessian_real += radial_derivative_real * transverse_real -
                    radial_derivative_imag * transverse_imag;
                hessian_imag += radial_derivative_real * transverse_imag +
                    radial_derivative_imag * transverse_real;
                tile_real[component] +=
                    g_real * current_real[component] -
                    g_imag * current_imag[component] +
                    inverse_k_squared * hessian_real;
                tile_imag[component] +=
                    g_real * current_imag[component] +
                    g_imag * current_real[component] +
                    inverse_k_squared * hessian_imag;
            }
        }
        for (int component = 0; component < 3; ++component) {
            total_real[component] +=
                reference_cosine * tile_real[component] +
                reference_sine * tile_imag[component];
            total_imag[component] +=
                reference_cosine * tile_imag[component] -
                reference_sine * tile_real[component];
        }
    }

    field_x_real[observation_index] = omega_mu * total_imag[0];
    field_x_imag[observation_index] = -omega_mu * total_real[0];
    field_y_real[observation_index] = omega_mu * total_imag[1];
    field_y_imag[observation_index] = -omega_mu * total_real[1];
    field_z_real[observation_index] = omega_mu * total_imag[2];
    field_z_imag[observation_index] = -omega_mu * total_real[2];
}

extern "C" __global__ void po_green_tiled_f64(
    const double *observation_x,
    const double *observation_y,
    const double *observation_z,
    const double *source_x,
    const double *source_y,
    const double *source_z,
    const double *current_x_real,
    const double *current_x_imag,
    const double *current_y_real,
    const double *current_y_imag,
    const double *current_z_real,
    const double *current_z_imag,
    const double wave_number,
    const int source_count,
    const int observation_count,
    double *field_x_real,
    double *field_x_imag,
    double *field_y_real,
    double *field_y_imag,
    double *field_z_real,
    double *field_z_imag)
{
    extern __shared__ double shared_values[];
    const int lane = threadIdx.x;
    const int tile_size = blockDim.x;
    double *shared_source_x = shared_values;
    double *shared_source_y = shared_source_x + tile_size;
    double *shared_source_z = shared_source_y + tile_size;
    double *shared_current_x_real = shared_source_z + tile_size;
    double *shared_current_x_imag = shared_current_x_real + tile_size;
    double *shared_current_y_real = shared_current_x_imag + tile_size;
    double *shared_current_y_imag = shared_current_y_real + tile_size;
    double *shared_current_z_real = shared_current_y_imag + tile_size;
    double *shared_current_z_imag = shared_current_z_real + tile_size;

    const int observation_index =
        blockIdx.x * blockDim.x + threadIdx.x;
    const bool active = observation_index < observation_count;
    const double x = active ? observation_x[observation_index] : 0.0;
    const double y = active ? observation_y[observation_index] : 0.0;
    const double z = active ? observation_z[observation_index] : 0.0;
    double sum_x_real = 0.0;
    double sum_x_imag = 0.0;
    double sum_y_real = 0.0;
    double sum_y_imag = 0.0;
    double sum_z_real = 0.0;
    double sum_z_imag = 0.0;

    for (int tile_start = 0;
            tile_start < source_count;
            tile_start += tile_size) {
        const int source_index = tile_start + lane;
        if (source_index < source_count) {
            shared_source_x[lane] = source_x[source_index];
            shared_source_y[lane] = source_y[source_index];
            shared_source_z[lane] = source_z[source_index];
            shared_current_x_real[lane] =
                current_x_real[source_index];
            shared_current_x_imag[lane] =
                current_x_imag[source_index];
            shared_current_y_real[lane] =
                current_y_real[source_index];
            shared_current_y_imag[lane] =
                current_y_imag[source_index];
            shared_current_z_real[lane] =
                current_z_real[source_index];
            shared_current_z_imag[lane] =
                current_z_imag[source_index];
        }
        __syncthreads();

        if (active) {
            const int remaining = source_count - tile_start;
            const int current_tile_count =
                remaining < tile_size ? remaining : tile_size;
            for (int tile_index = 0;
                    tile_index < current_tile_count;
                    ++tile_index) {
                accumulate_green_source(
                    x, y, z,
                    shared_source_x[tile_index],
                    shared_source_y[tile_index],
                    shared_source_z[tile_index],
                    shared_current_x_real[tile_index],
                    shared_current_x_imag[tile_index],
                    shared_current_y_real[tile_index],
                    shared_current_y_imag[tile_index],
                    shared_current_z_real[tile_index],
                    shared_current_z_imag[tile_index],
                    wave_number,
                    &sum_x_real, &sum_x_imag,
                    &sum_y_real, &sum_y_imag,
                    &sum_z_real, &sum_z_imag);
            }
        }
        __syncthreads();
    }

    if (active) {
        field_x_real[observation_index] = sum_x_real;
        field_x_imag[observation_index] = sum_x_imag;
        field_y_real[observation_index] = sum_y_real;
        field_y_imag[observation_index] = sum_y_imag;
        field_z_real[observation_index] = sum_z_real;
        field_z_imag[observation_index] = sum_z_imag;
    }
}
