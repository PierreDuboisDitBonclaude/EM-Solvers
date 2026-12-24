#include <cuda_runtime.h>
#include "bor_mom_quadrature.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using drd_bor_quadrature::Rule;
using drd_bor_quadrature::Rules;

constexpr double kPi = 3.141592653589793238462643383279502884;

struct Vec3 { double x, y, z; };
struct Cplx { double real, imag; };
struct Support {
    Vec3 centroid;
    Vec3 opposite;
    Vec3 vertex[3];
    double area;
    double sign;
};
struct Edge { Support support[2]; double length; };
struct Integral { Cplx vector; Cplx divergence; };
__host__ __device__ inline Vec3 add(Vec3 a, Vec3 b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
__host__ __device__ inline Vec3 subtract(Vec3 a, Vec3 b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
__host__ __device__ inline Vec3 scale(Vec3 a, double value) {
    return {a.x * value, a.y * value, a.z * value};
}
__host__ __device__ inline double dot(Vec3 a, Vec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
__host__ __device__ inline Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x};
}
__host__ __device__ inline double norm(Vec3 a) { return sqrt(dot(a, a)); }
__host__ __device__ inline Vec3 rotate(Vec3 a, double c, double s) {
    return {c * a.x - s * a.y, s * a.x + c * a.y, a.z};
}
__host__ __device__ inline Cplx make_cplx(double real, double imag) {
    return {real, imag};
}
__host__ __device__ inline Cplx cadd(Cplx a, Cplx b) {
    return {a.real + b.real, a.imag + b.imag};
}
__host__ __device__ inline Cplx csub(Cplx a, Cplx b) {
    return {a.real - b.real, a.imag - b.imag};
}
__host__ __device__ inline Cplx cmul(Cplx a, Cplx b) {
    return {a.real * b.real - a.imag * b.imag,
            a.real * b.imag + a.imag * b.real};
}
__host__ __device__ inline Cplx cscale(Cplx a, double value) {
    return {a.real * value, a.imag * value};
}
__device__ inline Cplx green(double distance, double wave_number) {
    const double phase = wave_number * distance;
    return cscale(make_cplx(cos(phase), sin(phase)),
                  1.0 / (4.0 * kPi * distance));
}
__device__ inline Vec3 basis_value(const Edge& edge, const Support& support,
                                   Vec3 point) {
    return scale(subtract(point, support.opposite),
        support.sign * edge.length / (2.0 * support.area));
}
__device__ inline double basis_divergence(const Edge& edge,
                                          const Support& support) {
    return support.sign * edge.length / support.area;
}
__device__ inline bool triangles_equal(const Support& first,
                                       const Support& second) {
    double scale_value = fmax(1.0, fmax(sqrt(first.area),
        fmax(sqrt(second.area), fmax(norm(first.centroid),
                                     norm(second.centroid)))));
    const double tolerance = 2.0e-11 * scale_value;
    if (norm(subtract(first.centroid, second.centroid)) > tolerance) return false;
    for (int i = 0; i < 3; ++i) {
        double nearest = 1.0e300;
        for (int j = 0; j < 3; ++j) {
            nearest = fmin(nearest,
                norm(subtract(first.vertex[i], second.vertex[j])));
        }
        if (nearest > tolerance) return false;
    }
    return true;
}

__device__ Integral product_integral(const Edge& test_edge,
                                     const Support& test_support,
                                     const Edge& source_edge,
                                     const Support& source_support,
                                     double wave_number, const Rule& rule) {
    Integral result{make_cplx(0, 0), make_cplx(0, 0)};
    const Vec3 te1 = subtract(test_support.vertex[1], test_support.vertex[0]);
    const Vec3 te2 = subtract(test_support.vertex[2], test_support.vertex[0]);
    const Vec3 se1 = subtract(source_support.vertex[1], source_support.vertex[0]);
    const Vec3 se2 = subtract(source_support.vertex[2], source_support.vertex[0]);
    const double tj = norm(cross(te1, te2));
    const double sj = norm(cross(se1, se2));
    const double td = basis_divergence(test_edge, test_support);
    const double sd = basis_divergence(source_edge, source_support);
    for (int itu = 0; itu < rule.n; ++itu) for (int itv = 0; itv < rule.n; ++itv) {
        const double tu = rule.x[itu];
        const double tv = (1.0 - tu) * rule.x[itv];
        const Vec3 tp = add(test_support.vertex[0],
            add(scale(te1, tu), scale(te2, tv)));
        const double tw = rule.w[itu] * rule.w[itv] * (1.0 - tu) * tj;
        const Vec3 tb = basis_value(test_edge, test_support, tp);
        for (int isu = 0; isu < rule.n; ++isu) for (int isv = 0; isv < rule.n; ++isv) {
            const double su = rule.x[isu];
            const double sv = (1.0 - su) * rule.x[isv];
            const Vec3 sp = add(source_support.vertex[0],
                add(scale(se1, su), scale(se2, sv)));
            const double sw = rule.w[isu] * rule.w[isv] * (1.0 - su) * sj;
            const double weight = tw * sw;
            const Cplx kernel = green(norm(subtract(tp, sp)), wave_number);
            result.vector = cadd(result.vector, cscale(kernel,
                dot(tb, basis_value(source_edge, source_support, sp)) * weight));
            result.divergence = cadd(result.divergence,
                cscale(kernel, td * sd * weight));
        }
    }
    return result;
}

__device__ Integral self_integral(const Edge& test_edge,
                                  const Support& test_support,
                                  const Edge& source_edge,
                                  const Support& source_support,
                                  double wave_number, const Rule& rule) {
    Integral result{make_cplx(0, 0), make_cplx(0, 0)};
    const Vec3 e1 = subtract(test_support.vertex[1], test_support.vertex[0]);
    const Vec3 e2 = subtract(test_support.vertex[2], test_support.vertex[0]);
    const double jacobian = norm(cross(e1, e2));
    const double td = basis_divergence(test_edge, test_support);
    const double sd = basis_divergence(source_edge, source_support);
    for (int io = 0; io < rule.n; ++io) for (int jo = 0; jo < rule.n; ++jo) {
        const double uo = rule.x[io];
        const double vo = (1.0 - uo) * rule.x[jo];
        const Vec3 observation = add(test_support.vertex[0],
            add(scale(e1, uo), scale(e2, vo)));
        const double ow = rule.w[io] * rule.w[jo] * (1.0 - uo) * jacobian;
        const Vec3 tb = basis_value(test_edge, test_support, observation);
        for (int part = 0; part < 3; ++part) {
            const Vec3 qa = subtract(source_support.vertex[part], observation);
            const Vec3 qb = subtract(source_support.vertex[(part + 1) % 3], observation);
            const double cross_norm = norm(cross(qa, qb));
            for (int iu = 0; iu < rule.n; ++iu) for (int iv = 0; iv < rule.n; ++iv) {
                const double u = rule.x[iu];
                const double v = rule.x[iv];
                const Vec3 direction = add(scale(qa, 1.0 - v), scale(qb, v));
                const Vec3 sp = add(observation, scale(direction, u));
                const double weight = ow * rule.w[iu] * rule.w[iv] *
                    u * cross_norm;
                const Cplx kernel = green(u * norm(direction), wave_number);
                result.vector = cadd(result.vector, cscale(kernel,
                    dot(tb, basis_value(source_edge, source_support, sp)) * weight));
                result.divergence = cadd(result.divergence,
                    cscale(kernel, td * sd * weight));
            }
        }
    }
    return result;
}

__device__ Integral support_integral(const Edge& test_edge,
                                     const Support& test_support,
                                     const Edge& source_edge,
                                     const Support& source_support,
                                     double wave_number, double near_ratio, const Rules& rules) {
    if (triangles_equal(test_support, source_support)) {
        return self_integral(test_edge, test_support, source_edge,
                             source_support, wave_number, rules.self);
    }
    const double separation = norm(subtract(test_support.centroid,
                                            source_support.centroid));
    const double size = sqrt(test_support.area) + sqrt(source_support.area);
    const Rule& rule = separation < near_ratio * size ? rules.near : rules.regular;
    return product_integral(test_edge, test_support, source_edge, source_support,
                            wave_number, rule);
}

__device__ Cplx edge_impedance(const Edge& test_edge,
                               const Edge& source_edge, double wave_number,
                               double omega, double mu0, double near_ratio, const Rules& rules) {
    Integral total{make_cplx(0, 0), make_cplx(0, 0)};
    for (int ti = 0; ti < 2; ++ti) for (int si = 0; si < 2; ++si) {
        const Integral local = support_integral(test_edge,
            test_edge.support[ti], source_edge, source_edge.support[si],
            wave_number, near_ratio, rules);
        total.vector = cadd(total.vector, local.vector);
        total.divergence = cadd(total.divergence, local.divergence);
    }
    const Cplx difference = csub(total.vector,
        cscale(total.divergence, 1.0 / (wave_number * wave_number)));
    return cmul(make_cplx(0.0, omega * mu0), difference);
}

__device__ inline Vec3 read_vec3(const double* data, std::size_t row,
                                 std::size_t rows) {
    return {data[row], data[row + rows], data[row + 2 * rows]};
}
__device__ Edge read_edge(const double* centroid, const double* area,
                          const double* opposite, const double* sign,
                          const double* length, const double* vertices,
                          std::size_t edge, std::size_t edge_count) {
    Edge result;
    result.length = length[edge];
    for (std::size_t support = 0; support < 2; ++support) {
        const std::size_t row = 2 * edge + support;
        result.support[support].centroid = read_vec3(centroid, row, 2 * edge_count);
        result.support[support].opposite = read_vec3(opposite, row, 2 * edge_count);
        result.support[support].area = area[edge + support * edge_count];
        result.support[support].sign = sign[edge + support * edge_count];
        for (std::size_t vertex = 0; vertex < 3; ++vertex) {
            result.support[support].vertex[vertex] = read_vec3(vertices,
                6 * edge + 3 * support + vertex, 6 * edge_count);
        }
    }
    return result;
}
__device__ Edge rotate_edge(const Edge& edge, double cosine, double sine) {
    Edge result = edge;
    for (int support = 0; support < 2; ++support) {
        result.support[support].centroid = rotate(edge.support[support].centroid,
                                                   cosine, sine);
        result.support[support].opposite = rotate(edge.support[support].opposite,
                                                   cosine, sine);
        for (int vertex = 0; vertex < 3; ++vertex) {
            result.support[support].vertex[vertex] =
                rotate(edge.support[support].vertex[vertex], cosine, sine);
        }
    }
    return result;
}

__global__ void assemble_kernel(const double* centroid, const double* area,
    const double* opposite, const double* sign, const double* length,
    const double* vertices, std::size_t edge_count, double wave_number,
    double omega, double mu0, int phi_count, const int* modes,
    std::size_t mode_count, double near_ratio, Rules rules, Cplx* output) {
    // A warp integrates one RWG pair across sectors, reusing the integral for all modes.
    const std::size_t thread = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t pair = thread / 32;
    const int lane = threadIdx.x & 31;
    const std::size_t pairs = edge_count * edge_count;
    if (pair >= pairs) return;
    const Edge test = read_edge(centroid, area, opposite, sign, length, vertices,
                                pair % edge_count, edge_count);
    const Edge source = read_edge(centroid, area, opposite, sign, length, vertices,
                                  pair / edge_count, edge_count);
    for (int base = 0; base < phi_count; base += 32) {
        const int sector = base + lane;
        const double alpha = 2.0 * kPi * sector / phi_count;
        Cplx value = make_cplx(0,0);
        if (sector < phi_count) {
            const Edge rotated = rotate_edge(source, cos(alpha), sin(alpha));
            value = edge_impedance(test, rotated, wave_number, omega, mu0, near_ratio, rules);
        }
        for (std::size_t m = 0; m < mode_count; ++m) {
            const double phase = modes[m] * alpha;
            Cplx term = cmul(make_cplx(cos(phase), sin(phase)), value);
            for (int step = 16; step; step /= 2) {
                term.real += __shfl_down_sync(0xffffffffu,term.real,step);
                term.imag += __shfl_down_sync(0xffffffffu,term.imag,step);
            }
            if (lane == 0) {
                const std::size_t index = pair + pairs*m;
                output[index] = base == 0 ? term : cadd(output[index],term);
            }
        }
    }
}

inline void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(status));
    }
}

template <typename T>
struct DeviceBuffer {
    T* value = nullptr;
    explicit DeviceBuffer(std::size_t count) {
        check(cudaMalloc(reinterpret_cast<void**>(&value), count * sizeof(T)),
              "cudaMalloc");
    }
    ~DeviceBuffer() { if (value != nullptr) cudaFree(value); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

double elapsed_seconds(cudaEvent_t begin, cudaEvent_t end) {
    float milliseconds = 0;
    check(cudaEventElapsedTime(&milliseconds, begin, end), "cudaEventElapsedTime");
    return static_cast<double>(milliseconds) * 1e-3;
}

void set_error(char* target, std::size_t capacity, const char* text) {
    if (target == nullptr || capacity == 0) return;
    std::snprintf(target, capacity, "%s", text == nullptr ? "" : text);
}

}  // namespace

extern "C" __declspec(dllexport) int drd_bor_mom_cuda_assemble_product_v2(
    const double* centroid, const double* area, const double* opposite,
    const double* sign, const double* length, const double* vertices,
    std::size_t edge_count, double wave_number, double omega, double mu0,
    int phi_count, const int* modes, std::size_t mode_count, double near_ratio,
    const double* quadrature, std::size_t rows,
    double* output_interleaved, double* timing, char* error_text,
    std::size_t error_capacity) {
    try {
        const auto total_begin = std::chrono::steady_clock::now();
        int device_count = 0;
        check(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
        if (device_count < 1) throw std::runtime_error("No CUDA device is available.");
        if (edge_count == 0 || mode_count == 0 || phi_count < 8 ||
                !(wave_number > 0) || !(omega > 0) || !(mu0 > 0) ||
                !(near_ratio > 0)) {
            throw std::invalid_argument("Invalid CUDA BoR-MoM assembly input.");
        }
        const std::size_t centroid_count = 6 * edge_count;
        const std::size_t area_count = 2 * edge_count;
        const std::size_t opposite_count = 6 * edge_count;
        const std::size_t sign_count = 2 * edge_count;
        const std::size_t length_count = edge_count;
        const std::size_t vertex_count = 18 * edge_count;
        const std::size_t output_count = edge_count * edge_count * mode_count;
        DeviceBuffer<double> d_centroid(centroid_count), d_area(area_count),
            d_opposite(opposite_count), d_sign(sign_count), d_length(length_count),
            d_vertices(vertex_count);
        const Rules host_rules = drd_bor_quadrature::parse(quadrature, rows);
        DeviceBuffer<double> d_rule(2 * rows);
        const Rules rules = drd_bor_quadrature::bind(host_rules.regular.n, host_rules.near.n,
            host_rules.self.n, d_rule.value, d_rule.value + rows);
        DeviceBuffer<int> d_modes(mode_count);
        DeviceBuffer<Cplx> d_output(output_count);
        cudaEvent_t h2d_begin, h2d_end, kernel_begin, kernel_end, d2h_begin, d2h_end;
        check(cudaEventCreate(&h2d_begin), "cudaEventCreate");
        check(cudaEventCreate(&h2d_end), "cudaEventCreate");
        check(cudaEventCreate(&kernel_begin), "cudaEventCreate");
        check(cudaEventCreate(&kernel_end), "cudaEventCreate");
        check(cudaEventCreate(&d2h_begin), "cudaEventCreate");
        check(cudaEventCreate(&d2h_end), "cudaEventCreate");
        check(cudaEventRecord(h2d_begin), "cudaEventRecord");
        check(cudaMemcpy(d_rule.value, quadrature + rows, 2 * rows * sizeof(double),
                         cudaMemcpyHostToDevice), "copy quadrature");
        check(cudaMemcpy(d_centroid.value, centroid, centroid_count * sizeof(double),
                         cudaMemcpyHostToDevice), "copy centroid");
        check(cudaMemcpy(d_area.value, area, area_count * sizeof(double),
                         cudaMemcpyHostToDevice), "copy area");
        check(cudaMemcpy(d_opposite.value, opposite, opposite_count * sizeof(double),
                         cudaMemcpyHostToDevice), "copy opposite");
        check(cudaMemcpy(d_sign.value, sign, sign_count * sizeof(double),
                         cudaMemcpyHostToDevice), "copy sign");
        check(cudaMemcpy(d_length.value, length, length_count * sizeof(double),
                         cudaMemcpyHostToDevice), "copy length");
        check(cudaMemcpy(d_vertices.value, vertices, vertex_count * sizeof(double),
                         cudaMemcpyHostToDevice), "copy vertices");
        check(cudaMemcpy(d_modes.value, modes, mode_count * sizeof(int),
                         cudaMemcpyHostToDevice), "copy modes");
        check(cudaEventRecord(h2d_end), "cudaEventRecord");
        check(cudaEventRecord(kernel_begin), "cudaEventRecord");
        constexpr int threads = 128;
        const std::size_t work = edge_count * edge_count * 32;
        const int blocks = static_cast<int>((work + threads - 1) / threads);
        assemble_kernel<<<blocks, threads>>>(d_centroid.value, d_area.value,
            d_opposite.value, d_sign.value, d_length.value, d_vertices.value,
            edge_count, wave_number, omega, mu0, phi_count, d_modes.value,
            mode_count, near_ratio, rules, d_output.value);
        check(cudaGetLastError(), "assemble kernel launch");
        check(cudaEventRecord(kernel_end), "cudaEventRecord");
        check(cudaEventRecord(d2h_begin), "cudaEventRecord");
        std::vector<Cplx> host_output(output_count);
        check(cudaMemcpy(host_output.data(), d_output.value,
                         output_count * sizeof(Cplx), cudaMemcpyDeviceToHost),
              "copy output");
        check(cudaEventRecord(d2h_end), "cudaEventRecord");
        check(cudaEventSynchronize(d2h_end), "cudaEventSynchronize");
        for (std::size_t index = 0; index < output_count; ++index) {
            output_interleaved[2 * index] = host_output[index].real;
            output_interleaved[2 * index + 1] = host_output[index].imag;
        }
        timing[0] = elapsed_seconds(h2d_begin, h2d_end);
        timing[1] = elapsed_seconds(kernel_begin, kernel_end);
        timing[2] = elapsed_seconds(d2h_begin, d2h_end);
        timing[3] = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - total_begin).count();
        timing[4] = static_cast<double>(device_count);
        cudaEventDestroy(h2d_begin); cudaEventDestroy(h2d_end);
        cudaEventDestroy(kernel_begin); cudaEventDestroy(kernel_end);
        cudaEventDestroy(d2h_begin); cudaEventDestroy(d2h_end);
        set_error(error_text, error_capacity, "");
        return 0;
    } catch (const std::exception& exception) {
        set_error(error_text, error_capacity, exception.what());
        return 1;
    }
}
