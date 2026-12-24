#include "mex.h"

#include <algorithm>
#include <cmath>
#include <limits>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

#ifndef OCTAVE_API_VERSION_NUMBER
void lock_openmp_runtime() {
    static bool locked=false;
    if (!locked) { mexLock(); locked=true; }
}
#else
void lock_openmp_runtime() {}
#endif

double scalar(const mxArray* value,const char* name) {
    if (!mxIsDouble(value) || mxIsSparse(value) || mxIsComplex(value) ||
            mxGetNumberOfElements(value)!=1)
        mexErrMsgIdAndTxt("drd:modalInteriorNeumannType",
            "%s must be a real Double scalar.",name);
    return mxGetScalar(value);
}

} // namespace

void mexFunction(int nlhs,mxArray* plhs[],int nrhs,const mxArray* prhs[]) {
    lock_openmp_runtime();
    if (nrhs!=2 || nlhs!=3)
        mexErrMsgIdAndTxt("drd:modalInteriorNeumannUsage",
            "Use [y,y2,diagnostics]=po_modal_interior_neumann_batch_mex(N,kr).");
    const double n_value=scalar(prhs[0],"N");
    if (n_value<1.0 || std::floor(n_value)!=n_value || n_value>200000000.0)
        mexErrMsgIdAndTxt("drd:modalInteriorNeumannOrder","Invalid N.");
    if (!mxIsDouble(prhs[1]) || mxIsSparse(prhs[1]) || mxIsComplex(prhs[1]))
        mexErrMsgIdAndTxt("drd:modalInteriorNeumannArgument",
            "kr must be a real Double array.");
    const int N=static_cast<int>(n_value);
    const mwSize ring_count=mxGetNumberOfElements(prhs[1]);
    if (ring_count<1)
        mexErrMsgIdAndTxt("drd:modalInteriorNeumannArgument","kr is empty.");
    const double* x=mxGetPr(prhs[1]);
    plhs[0]=mxCreateDoubleMatrix(ring_count,N,mxREAL);
    plhs[1]=mxCreateDoubleMatrix(ring_count,N,mxREAL);
    plhs[2]=mxCreateDoubleMatrix(ring_count,4,mxREAL);
    double* output_y=mxGetPr(plhs[0]);
    double* output_y2=mxGetPr(plhs[1]);
    double* diagnostics=mxGetPr(plhs[2]);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic,1)
#endif
    for (long long ring=0;ring<static_cast<long long>(ring_count);++ring) {
        const double argument=x[ring];
        bool failed=!(argument>0.0) || !std::isfinite(argument);
        bool unsafe=!failed && argument<=static_cast<double>(N+1)+20.0;
        double y_previous=0.0,y_current=0.0;
        if (!failed) {
            const double sine=std::sin(argument);
            const double cosine=std::cos(argument);
            y_previous=-cosine/argument;
            y_current=-cosine/(argument*argument)-sine/argument;
        }
        double maximum_residual=0.0;
        double maximum_magnitude=std::max(std::abs(y_previous),std::abs(y_current));
        for (int n=1;n<=N && !failed;++n) {
            const double y_next=(2.0*n+1.0)/argument*y_current-y_previous;
            const double radial_two=((n+1.0)*y_previous-n*y_next)/(2.0*n+1.0);
            if (!std::isfinite(y_current) || !std::isfinite(radial_two) ||
                    !std::isfinite(y_next)) {
                failed=true;
                break;
            }
            const long long index=ring+static_cast<long long>(ring_count)*(n-1);
            output_y[index]=y_current;
            output_y2[index]=radial_two;
            const double predicted=(2.0*n+1.0)/argument*y_current-y_previous;
            const double denominator=std::max({std::abs(y_next),
                std::abs((2.0*n+1.0)/argument*y_current),
                std::abs(y_previous),std::numeric_limits<double>::min()});
            maximum_residual=std::max(maximum_residual,
                std::abs(y_next-predicted)/denominator);
            maximum_magnitude=std::max(maximum_magnitude,
                std::max(std::abs(y_next),std::abs(radial_two)));
            y_previous=y_current;
            y_current=y_next;
        }
        diagnostics[ring+ring_count*0]=maximum_residual;
        diagnostics[ring+ring_count*1]=maximum_magnitude;
        diagnostics[ring+ring_count*2]=unsafe?1.0:0.0;
        diagnostics[ring+ring_count*3]=failed?1.0:0.0;
    }
}
