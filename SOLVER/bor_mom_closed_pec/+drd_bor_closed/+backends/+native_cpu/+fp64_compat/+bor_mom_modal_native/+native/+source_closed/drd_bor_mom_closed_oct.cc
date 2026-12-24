#include <octave/oct.h>

#include <complex>
#include <stdexcept>
#include <vector>

#include "bor_mom_modal_core.hpp"
#include "bor_mom_cuda_loader.hpp"

namespace {

Matrix matrix_with_columns(const octave_value& value, const char* name,
                           octave_idx_type columns) {
    Matrix result = value.matrix_value();
    if (result.columns() != columns) {
        error("%s must have %lld columns.", name,
            static_cast<long long>(columns));
    }
    return result;
}

ComplexNDArray complex_cube(octave_idx_type rows, octave_idx_type columns,
                            octave_idx_type pages,
                            const std::vector<std::complex<double>>& values) {
    dim_vector dimensions(rows, columns, pages);
    ComplexNDArray result(dimensions);
    std::copy(values.begin(), values.end(), result.fortran_vec());
    return result;
}

}  // namespace

DEFUN_DLD(drd_bor_mom_closed_oct, args, nargout,
          "Native modal assembly for closed PEC BoR-MoM.") {
    try {
        const std::string command = args(0).string_value();
        if (args.length() != 15 || nargout > 2 ||
                (command != "assemble" && command != "assemble_cuda")) {
            print_usage();
        }
        Matrix centroid = matrix_with_columns(args(1), "centroids", 3);
        Matrix area = matrix_with_columns(args(2), "areas", 2);
        Matrix opposite = matrix_with_columns(args(3), "opposites", 3);
        Matrix signs = matrix_with_columns(args(4), "support signs", 2);
        Matrix lengths = matrix_with_columns(args(5), "edge lengths", 1);
        Matrix vertices = matrix_with_columns(args(6), "vertices", 3);
        Matrix modes_matrix = matrix_with_columns(args(11), "modes", 1);
        Matrix quadrature = matrix_with_columns(args(14), "quadrature", 3);
        const auto rules = drd_bor_quadrature::parse(quadrature.fortran_vec(), quadrature.rows());
        const octave_idx_type edge_count = area.rows();
        if (centroid.rows() != 2 * edge_count ||
                opposite.rows() != 2 * edge_count ||
                lengths.rows() != edge_count ||
                vertices.rows() != 6 * edge_count) {
            error("Inconsistent modal BoR-MoM topology dimensions.");
        }
        std::vector<int> modes(static_cast<std::size_t>(modes_matrix.rows()));
        for (octave_idx_type index = 0; index < modes_matrix.rows(); ++index) {
            modes[static_cast<std::size_t>(index)] =
                static_cast<int>(modes_matrix(index, 0));
        }
        std::vector<std::complex<double>> output(
            static_cast<std::size_t>(edge_count) *
            static_cast<std::size_t>(edge_count) * modes.size());
        ColumnVector timing(5, 0.0);
        if (command == "assemble_cuda") {
            const auto cuda = drd_bor_mom_cuda_loader::assemble(
                "drd_bor_mom_closed_cuda.dll", centroid.fortran_vec(),
                area.fortran_vec(), opposite.fortran_vec(), signs.fortran_vec(),
                lengths.fortran_vec(), vertices.fortran_vec(),
                static_cast<std::size_t>(edge_count), args(7).double_value(),
                args(8).double_value(), args(9).double_value(),
                args(10).int_value(), modes, args(12).double_value(),
                quadrature.fortran_vec(), quadrature.rows());
            for (std::size_t index = 0; index < output.size(); ++index) {
                output[index] = std::complex<double>(
                    cuda.interleaved_output[2 * index],
                    cuda.interleaved_output[2 * index + 1]);
            }
            timing(0) = cuda.host_to_device_seconds;
            timing(1) = cuda.kernel_seconds;
            timing(2) = cuda.device_to_host_seconds;
            timing(3) = cuda.total_seconds;
            timing(4) = cuda.device_count;
        } else {
            const auto edges = drd_bor_mom_modal::read_edges(
                centroid.fortran_vec(), area.fortran_vec(),
                opposite.fortran_vec(), signs.fortran_vec(),
                lengths.fortran_vec(), vertices.fortran_vec(),
                static_cast<std::size_t>(edge_count));
            drd_bor_mom_modal::assemble(edges, args(7).double_value(),
                args(8).double_value(), args(9).double_value(),
                args(10).int_value(), modes, args(12).double_value(),
                args(13).int_value(), rules, output.data());
        }
        octave_value_list result;
        if (nargout >= 1) {
            result(0) = complex_cube(edge_count, edge_count,
                modes_matrix.rows(), output);
        }
        if (nargout >= 2) result(1) = timing;
        return result;
    } catch (const std::exception& exception) {
        error("Native closed BoR-MoM error: %s", exception.what());
    }
    return octave_value_list();
}
