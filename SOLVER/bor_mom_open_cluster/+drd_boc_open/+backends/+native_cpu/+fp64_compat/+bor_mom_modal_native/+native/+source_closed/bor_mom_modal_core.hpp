#ifndef DRD_BOR_MOM_MODAL_CORE_HPP
#define DRD_BOR_MOM_MODAL_CORE_HPP

#include <algorithm>
#include "bor_mom_quadrature.hpp"
#include <cmath>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <thread>
#include <vector>

namespace drd_bor_mom_modal {

using drd_bor_quadrature::Rule;
using drd_bor_quadrature::Rules;
using Complex = std::complex<double>;
constexpr double kPi = 3.141592653589793238462643383279502884;

struct Vec3 {
    double x, y, z;
};

inline Vec3 add(const Vec3& a, const Vec3& b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
inline Vec3 subtract(const Vec3& a, const Vec3& b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
inline Vec3 scale(const Vec3& a, double value) {
    return {a.x * value, a.y * value, a.z * value};
}
inline double dot(const Vec3& a, const Vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y,
            a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x};
}
inline double norm(const Vec3& a) { return std::sqrt(dot(a, a)); }
inline Vec3 rotate(const Vec3& a, double cosine, double sine) {
    return {cosine * a.x - sine * a.y,
            sine * a.x + cosine * a.y, a.z};
}

struct Support {
    Vec3 centroid;
    Vec3 opposite;
    Vec3 vertex[3];
    double area;
    double sign;
};

struct Edge {
    Support support[2];
    double length;
};

struct Integral {
    Complex vector;
    Complex divergence;
};

inline std::size_t offset(std::size_t row, std::size_t column,
                          std::size_t row_count) {
    return row + column * row_count;
}

inline int effective_threads(int requested) {
    if (requested > 0) return requested;
    const unsigned int detected = std::thread::hardware_concurrency();
    return detected == 0 ? 1 : static_cast<int>(detected);
}

template <typename Function>
void parallel_for(std::size_t count, int requested, const Function& function) {
    const std::size_t worker_count = std::min<std::size_t>(count,
        static_cast<std::size_t>(std::max(1, effective_threads(requested))));
    if (worker_count <= 1) {
        for (std::size_t index = 0; index < count; ++index) function(index);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(worker_count);
    const std::size_t base = count / worker_count;
    const std::size_t remainder = count % worker_count;
    std::size_t begin = 0;
    for (std::size_t worker = 0; worker < worker_count; ++worker) {
        const std::size_t end = begin + base + (worker < remainder ? 1 : 0);
        workers.emplace_back([begin, end, &function]() {
            for (std::size_t index = begin; index < end; ++index) function(index);
        });
        begin = end;
    }
    for (std::thread& worker : workers) worker.join();
}

inline Complex green(double distance, double wave_number) {
    if (!(distance > 0.0)) {
        throw std::runtime_error("BoR-MoM Green distance is not positive.");
    }
    const double phase = wave_number * distance;
    return Complex(std::cos(phase), std::sin(phase)) /
        (4.0 * kPi * distance);
}

inline Vec3 basis_value(const Edge& edge, const Support& support,
                        const Vec3& point) {
    return scale(subtract(point, support.opposite),
        support.sign * edge.length / (2.0 * support.area));
}

inline double basis_divergence(const Edge& edge, const Support& support) {
    return support.sign * edge.length / support.area;
}

template <typename Function>
inline void triangle_rule(const Support& support, const double* nodes,
                          const double* weights, int order,
                          const Function& function) {
    const Vec3 e1 = subtract(support.vertex[1], support.vertex[0]);
    const Vec3 e2 = subtract(support.vertex[2], support.vertex[0]);
    const double jacobian = norm(cross(e1, e2));
    for (int iu = 0; iu < order; ++iu) {
        for (int iv = 0; iv < order; ++iv) {
            const double u = nodes[iu];
            const double v = (1.0 - u) * nodes[iv];
            const Vec3 point = add(support.vertex[0],
                add(scale(e1, u), scale(e2, v)));
            const double weight = weights[iu] * weights[iv] *
                (1.0 - u) * jacobian;
            function(point, weight);
        }
    }
}

inline bool triangles_equal(const Support& first, const Support& second) {
    const double scale_value = std::max({1.0, std::sqrt(first.area),
        std::sqrt(second.area), norm(first.centroid), norm(second.centroid)});
    const double tolerance = 2.0e-11 * scale_value;
    if (norm(subtract(first.centroid, second.centroid)) > tolerance) return false;
    for (int i = 0; i < 3; ++i) {
        double nearest = 1.0e300;
        for (int j = 0; j < 3; ++j) {
            nearest = std::min(nearest,
                norm(subtract(first.vertex[i], second.vertex[j])));
        }
        if (nearest > tolerance) return false;
    }
    return true;
}

inline Integral product_integral(const Edge& test_edge,
                                 const Support& test_support,
                                 const Edge& source_edge,
                                 const Support& source_support,
                                 double wave_number, const Rule& rule) {
    Integral result{Complex(0.0, 0.0), Complex(0.0, 0.0)};
    const double test_div = basis_divergence(test_edge, test_support);
    const double source_div = basis_divergence(source_edge, source_support);
    triangle_rule(test_support, rule.x, rule.w, rule.n,
        [&](const Vec3& test_point, double test_weight) {
        const Vec3 test_basis = basis_value(test_edge, test_support, test_point);
        triangle_rule(source_support, rule.x, rule.w, rule.n,
            [&](const Vec3& source_point, double source_weight) {
                const Complex kernel = green(norm(subtract(test_point,
                    source_point)), wave_number);
                const double weight = test_weight * source_weight;
                result.vector += kernel * dot(test_basis,
                    basis_value(source_edge, source_support, source_point)) * weight;
                result.divergence += kernel * test_div * source_div * weight;
            });
    });
    return result;
}

inline Integral self_integral(const Edge& test_edge,
                              const Support& test_support,
                              const Edge& source_edge,
                              const Support& source_support,
                              double wave_number, const Rule& rule) {
    Integral result{Complex(0.0, 0.0), Complex(0.0, 0.0)};
    const double test_div = basis_divergence(test_edge, test_support);
    const double source_div = basis_divergence(source_edge, source_support);
    triangle_rule(test_support, rule.x, rule.w, rule.n,
        [&](const Vec3& observation, double outer_weight) {
        const Vec3 test_basis = basis_value(test_edge, test_support, observation);
        for (int part = 0; part < 3; ++part) {
            const Vec3 qa = subtract(source_support.vertex[part], observation);
            const Vec3 qb = subtract(source_support.vertex[(part + 1) % 3],
                                     observation);
            const double cross_norm = norm(cross(qa, qb));
            for (int iu = 0; iu < rule.n; ++iu) {
                for (int iv = 0; iv < rule.n; ++iv) {
                    const double u = rule.x[iu];
                    const double v = rule.x[iv];
                    const Vec3 direction = add(scale(qa, 1.0 - v), scale(qb, v));
                    const Vec3 source_point = add(observation, scale(direction, u));
                    const double distance = u * norm(direction);
                    const double weight = outer_weight * rule.w[iu] * rule.w[iv] *
                        u * cross_norm;
                    const Complex kernel = green(distance, wave_number);
                    result.vector += kernel * dot(test_basis,
                        basis_value(source_edge, source_support, source_point)) * weight;
                    result.divergence += kernel * test_div * source_div * weight;
                }
            }
        }
    });
    return result;
}

inline Integral support_integral(const Edge& test_edge,
                                 const Support& test_support,
                                 const Edge& source_edge,
                                 const Support& source_support,
                                 double wave_number,
                                 double near_ratio, const Rules& rules) {
    if (triangles_equal(test_support, source_support)) {
        return self_integral(test_edge, test_support, source_edge,
                             source_support, wave_number, rules.self);
    }
    const double separation = norm(subtract(test_support.centroid,
                                            source_support.centroid));
    const double size = std::sqrt(test_support.area) +
                        std::sqrt(source_support.area);
    const Rule& rule = separation < near_ratio * size ? rules.near : rules.regular;
    return product_integral(test_edge, test_support, source_edge, source_support,
                            wave_number, rule);
}

inline Edge rotate_edge(const Edge& edge, double cosine, double sine) {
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

inline Complex edge_impedance(const Edge& test_edge, const Edge& source_edge,
                              double wave_number, double omega, double mu0,
                              double near_ratio, const Rules& rules) {
    Integral total{Complex(0.0, 0.0), Complex(0.0, 0.0)};
    for (int test_support = 0; test_support < 2; ++test_support) {
        for (int source_support = 0; source_support < 2; ++source_support) {
            const Integral local = support_integral(test_edge,
                test_edge.support[test_support], source_edge,
                source_edge.support[source_support], wave_number, near_ratio, rules);
            total.vector += local.vector;
            total.divergence += local.divergence;
        }
    }
    return Complex(0.0, omega * mu0) *
        (total.vector - total.divergence / (wave_number * wave_number));
}

inline Vec3 read_vec3(const double* data, std::size_t row,
                      std::size_t row_count) {
    return {data[offset(row, 0, row_count)],
            data[offset(row, 1, row_count)],
            data[offset(row, 2, row_count)]};
}

inline std::vector<Edge> read_edges(const double* centroid,
                                    const double* area,
                                    const double* opposite,
                                    const double* sign,
                                    const double* length,
                                    const double* vertices,
                                    std::size_t edge_count) {
    std::vector<Edge> edges(edge_count);
    for (std::size_t edge = 0; edge < edge_count; ++edge) {
        edges[edge].length = length[edge];
        if (!(edges[edge].length > 0.0)) {
            throw std::invalid_argument("BoR-MoM edge length must be positive.");
        }
        for (std::size_t support = 0; support < 2; ++support) {
            const std::size_t row = 2 * edge + support;
            Support& item = edges[edge].support[support];
            item.centroid = read_vec3(centroid, row, 2 * edge_count);
            item.opposite = read_vec3(opposite, row, 2 * edge_count);
            item.area = area[offset(edge, support, edge_count)];
            item.sign = sign[offset(edge, support, edge_count)];
            for (std::size_t vertex = 0; vertex < 3; ++vertex) {
                const std::size_t vertex_row = 6 * edge + 3 * support + vertex;
                item.vertex[vertex] = read_vec3(vertices, vertex_row,
                                                6 * edge_count);
            }
            if (!(item.area > 0.0) || std::abs(item.sign) != 1.0) {
                throw std::invalid_argument("Invalid BoR-MoM support geometry.");
            }
        }
    }
    return edges;
}

inline void assemble(const std::vector<Edge>& edges,
                     double wave_number, double omega, double mu0,
                     int phi_count, const std::vector<int>& modes,
                     double near_ratio, int requested_threads, const Rules& rules,
                     Complex* output) {
    const std::size_t edge_count = edges.size();
    const std::size_t mode_count = modes.size();
    if (edge_count == 0 || mode_count == 0 || phi_count < 8 ||
        !(wave_number > 0.0) || !(omega > 0.0) || !(mu0 > 0.0) ||
        !(near_ratio > 0.0)) {
        throw std::invalid_argument("Invalid modal BoR-MoM assembly input.");
    }
    std::fill(output, output + edge_count * edge_count * mode_count,
              Complex(0.0, 0.0));
    std::vector<double> cosine(phi_count), sine(phi_count);
    std::vector<std::vector<Complex>> phase(mode_count,
        std::vector<Complex>(phi_count));
    for (int sector = 0; sector < phi_count; ++sector) {
        const double alpha = 2.0 * kPi * sector / phi_count;
        cosine[sector] = std::cos(alpha);
        sine[sector] = std::sin(alpha);
        for (std::size_t mode = 0; mode < mode_count; ++mode) {
            phase[mode][sector] = std::polar(1.0, modes[mode] * alpha);
        }
    }
    parallel_for(edge_count, requested_threads, [&](std::size_t test) {
        std::vector<Complex> accumulator(edge_count * mode_count,
                                          Complex(0.0, 0.0));
        for (int sector = 0; sector < phi_count; ++sector) {
            for (std::size_t source = 0; source < edge_count; ++source) {
                const Edge rotated = rotate_edge(edges[source], cosine[sector],
                                                  sine[sector]);
                const Complex value = edge_impedance(edges[test], rotated,
                    wave_number, omega, mu0, near_ratio, rules);
                for (std::size_t mode = 0; mode < mode_count; ++mode) {
                    accumulator[source + mode * edge_count] +=
                        phase[mode][sector] * value;
                }
            }
        }
        for (std::size_t mode = 0; mode < mode_count; ++mode) {
            for (std::size_t source = 0; source < edge_count; ++source) {
                output[test + source * edge_count +
                       mode * edge_count * edge_count] =
                    accumulator[source + mode * edge_count];
            }
        }
    });
}

}  // namespace drd_bor_mom_modal

#endif
