#include "mex.h"

#include <complex>
#include <stdexcept>
#include <vector>

#include "bor_mom_modal_core.hpp"
#include "bor_mom_cuda_loader.hpp"

namespace {

void require_matrix(const mxArray* value, const char* name, mwSize columns) {
    if (!mxIsDouble(value) || mxIsSparse(value) || mxIsComplex(value) ||
            mxGetNumberOfDimensions(value) != 2 || mxGetN(value) != columns) {
        mexErrMsgIdAndTxt("DRD:BoRMomNative:Input",
            "%s must be a real full Double matrix with %u columns.",
            name, static_cast<unsigned>(columns));
    }
}

std::string text_value(const mxArray* value) {
    if (!mxIsChar(value)) {
        mexErrMsgIdAndTxt("DRD:BoRMomNative:Input", "Command must be text.");
    }
    char* raw = mxArrayToString(value);
    std::string result(raw == nullptr ? "" : raw);
    mxFree(raw);
    return result;
}

mxArray* output_cube(mwSize edge_count, mwSize mode_count,
                     const std::vector<std::complex<double>>& values) {
    const mwSize dimensions[3] = {edge_count, edge_count, mode_count};
    mxArray* result = mxCreateNumericArray(3, dimensions, mxDOUBLE_CLASS,
                                           mxCOMPLEX);
#if MX_HAS_INTERLEAVED_COMPLEX
    mxComplexDouble* output = mxGetComplexDoubles(result);
    for (std::size_t index = 0; index < values.size(); ++index) {
        output[index].real = values[index].real();
        output[index].imag = values[index].imag();
    }
#else
    double* real_part = mxGetPr(result);
    double* imag_part = mxGetPi(result);
    for (std::size_t index = 0; index < values.size(); ++index) {
        real_part[index] = values[index].real();
        imag_part[index] = values[index].imag();
    }
#endif
    return result;
}

}  // namespace

void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    try {
        const std::string command = text_value(prhs[0]);
        if (nrhs != 15 || nlhs > 2 ||
                (command != "assemble" && command != "assemble_cuda")) {
            mexErrMsgIdAndTxt("DRD:BoRMomNative:Usage",
                "[Z,t]=drd_bor_mom_closed_mex(command,centroid,area,opposite,sign,length,vertices,k,omega,mu0,nphi,modes,near,threads,quadrature)");
        }
        require_matrix(prhs[1], "centroids", 3);
        require_matrix(prhs[2], "areas", 2);
        require_matrix(prhs[3], "opposites", 3);
        require_matrix(prhs[4], "support signs", 2);
        require_matrix(prhs[5], "edge lengths", 1);
        require_matrix(prhs[6], "vertices", 3);
        require_matrix(prhs[11], "modes", 1);
        require_matrix(prhs[14], "quadrature", 3);
        const double* quadrature = mxGetDoubles(prhs[14]);
        const mwSize rows = mxGetM(prhs[14]);
        const auto rules = drd_bor_quadrature::parse(quadrature, rows);
        const mwSize edge_count = mxGetM(prhs[2]);
        const mwSize mode_count = mxGetM(prhs[11]);
        if (mxGetM(prhs[1]) != 2 * edge_count ||
                mxGetM(prhs[3]) != 2 * edge_count ||
                mxGetM(prhs[5]) != edge_count ||
                mxGetM(prhs[6]) != 6 * edge_count) {
            mexErrMsgIdAndTxt("DRD:BoRMomNative:Input",
                "Inconsistent modal topology dimensions.");
        }
        std::vector<int> modes(mode_count);
        const double* mode_data = mxGetDoubles(prhs[11]);
        for (mwSize index = 0; index < mode_count; ++index) {
            modes[index] = static_cast<int>(mode_data[index]);
        }
        std::vector<std::complex<double>> output(
            static_cast<std::size_t>(edge_count) * edge_count * mode_count);
        double timing[5] = {0, 0, 0, 0, 0};
        if (command == "assemble_cuda") {
            const auto cuda = drd_bor_mom_cuda_loader::assemble(
                "drd_bor_mom_closed_cuda.dll", mxGetDoubles(prhs[1]),
                mxGetDoubles(prhs[2]), mxGetDoubles(prhs[3]),
                mxGetDoubles(prhs[4]), mxGetDoubles(prhs[5]),
                mxGetDoubles(prhs[6]), edge_count, mxGetScalar(prhs[7]),
                mxGetScalar(prhs[8]), mxGetScalar(prhs[9]),
                static_cast<int>(mxGetScalar(prhs[10])), modes,
                mxGetScalar(prhs[12]), quadrature, rows);
            for (std::size_t index = 0; index < output.size(); ++index) {
                output[index] = std::complex<double>(
                    cuda.interleaved_output[2 * index],
                    cuda.interleaved_output[2 * index + 1]);
            }
            timing[0] = cuda.host_to_device_seconds;
            timing[1] = cuda.kernel_seconds;
            timing[2] = cuda.device_to_host_seconds;
            timing[3] = cuda.total_seconds;
            timing[4] = cuda.device_count;
        } else {
            const auto edges = drd_bor_mom_modal::read_edges(
                mxGetDoubles(prhs[1]), mxGetDoubles(prhs[2]),
                mxGetDoubles(prhs[3]), mxGetDoubles(prhs[4]),
                mxGetDoubles(prhs[5]), mxGetDoubles(prhs[6]), edge_count);
            drd_bor_mom_modal::assemble(edges, mxGetScalar(prhs[7]),
                mxGetScalar(prhs[8]), mxGetScalar(prhs[9]),
                static_cast<int>(mxGetScalar(prhs[10])), modes,
                mxGetScalar(prhs[12]), static_cast<int>(mxGetScalar(prhs[13])),
                rules, output.data());
        }
        if (nlhs >= 1) plhs[0] = output_cube(edge_count, mode_count, output);
        if (nlhs >= 2) {
            plhs[1] = mxCreateDoubleMatrix(5, 1, mxREAL);
            std::copy(timing, timing + 5, mxGetDoubles(plhs[1]));
        }
    } catch (const std::exception& exception) {
        mexErrMsgIdAndTxt("DRD:BoRMomNative:Runtime", "%s", exception.what());
    }
}
