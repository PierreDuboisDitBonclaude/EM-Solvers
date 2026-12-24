#ifndef DRD_BOR_MOM_CUDA_LOADER_HPP
#define DRD_BOR_MOM_CUDA_LOADER_HPP

#ifdef _WIN32
#include <windows.h>
#else
#error The current BoR-MoM CUDA loader is implemented for Windows.
#endif

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace drd_bor_mom_cuda_loader {

using AssembleFunction = int (*)(const double*, const double*, const double*,
    const double*, const double*, const double*, std::size_t, double, double,
    double, int, const int*, std::size_t, double, const double*, std::size_t, double*, double*, char*,
    std::size_t);

struct Result {
    std::vector<double> interleaved_output;
    double host_to_device_seconds = 0.0;
    double kernel_seconds = 0.0;
    double device_to_host_seconds = 0.0;
    double total_seconds = 0.0;
    int device_count = 0;
};

inline Result assemble(const char* library_name, const double* centroid,
                       const double* area, const double* opposite,
                       const double* sign, const double* length,
                       const double* vertices, std::size_t edge_count,
                       double wave_number, double omega, double mu0,
                       int phi_count, const std::vector<int>& modes,
                       double near_ratio, const double* quadrature, std::size_t rows) {
    HMODULE library = LoadLibraryA(library_name);
    if (library == nullptr) {
        throw std::runtime_error(std::string("Cannot load CUDA library: ") +
                                 library_name);
    }
    struct LibraryGuard {
        HMODULE handle;
        ~LibraryGuard() { if (handle != nullptr) FreeLibrary(handle); }
    } guard{library};
    const auto function = reinterpret_cast<AssembleFunction>(
        GetProcAddress(library, "drd_bor_mom_cuda_assemble_product_v2"));
    if (function == nullptr) {
        throw std::runtime_error("Outdated BOR CUDA library: the direct product quadrature entry point is missing.");
    }
    const std::size_t value_count = edge_count * edge_count * modes.size();
    Result result;
    result.interleaved_output.resize(2 * value_count);
    double timing[5] = {0, 0, 0, 0, 0};
    char error_text[1024] = {0};
    const int status = function(centroid, area, opposite, sign, length,
        vertices, edge_count, wave_number, omega, mu0, phi_count,
        modes.data(), modes.size(), near_ratio, quadrature, rows,
        result.interleaved_output.data(), timing, error_text,
        sizeof(error_text));
    if (status != 0) {
        throw std::runtime_error(error_text[0] == '\0' ?
            "Unknown CUDA assembly failure." : error_text);
    }
    result.host_to_device_seconds = timing[0];
    result.kernel_seconds = timing[1];
    result.device_to_host_seconds = timing[2];
    result.total_seconds = timing[3];
    result.device_count = static_cast<int>(timing[4]);
    return result;
}

}  // namespace drd_bor_mom_cuda_loader

#endif
