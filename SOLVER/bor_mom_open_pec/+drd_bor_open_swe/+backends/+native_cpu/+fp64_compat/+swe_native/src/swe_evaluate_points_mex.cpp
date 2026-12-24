#include "mex.h"
#include "swe_point_cpu.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

void mexFunction(int nlhs,mxArray* plhs[],int nrhs,const mxArray* prhs[]) {
#ifdef SWE_LOCK_OPENMP_RUNTIME
    static bool runtime_locked=false;
    if (!runtime_locked) { mexLock(); runtime_locked=true; }
#endif
    if ((nrhs!=6 && nrhs!=7) || nlhs!=7)
        mexErrMsgIdAndTxt("swe:pointUsage",
            "Inputs Q,r,theta,phi,k,alpha[,farfield]; seven outputs.");
    for (int i=0;i<6;++i) swe_native::require_double(prhs[i],"input");
    const mwSize* qdims=mxGetDimensions(prhs[0]);
    const int M=static_cast<int>(qdims[1]);
    const int N=static_cast<int>(qdims[2]);
    const int point_count=static_cast<int>(mxGetNumberOfElements(prhs[1]));
    if (M!=2*N+1 || mxGetNumberOfElements(prhs[2])!=static_cast<mwSize>(point_count)
        || mxGetNumberOfElements(prhs[3])!=static_cast<mwSize>(point_count)
        || mxGetNumberOfElements(prhs[5])!=static_cast<mwSize>(M*N))
        mexErrMsgIdAndTxt("swe:pointShape","Input shapes are inconsistent.");

    const mwSize dims[2]={static_cast<mwSize>(point_count),1};
    for (int output=0;output<6;++output)
        plhs[output]=mxCreateNumericArray(2,dims,mxDOUBLE_CLASS,mxCOMPLEX);
    plhs[6]=mxCreateDoubleMatrix(point_count,1,mxREAL);
    double* output_real[6]; double* output_imag[6];
    for (int component=0;component<6;++component) {
        output_real[component]=mxGetPr(plhs[component]);
        output_imag[component]=mxGetPi(plhs[component]);
    }
    // The common worker uses component-major contiguous storage.  MATLAB's
    // six output arrays are separate, so evaluate into temporary planes.
    std::vector<double> real_planes(static_cast<size_t>(6)*point_count);
    std::vector<double> imag_planes(static_cast<size_t>(6)*point_count);
    double* status=mxGetPr(plhs[6]);
    const double* qreal=mxGetPr(prhs[0]);
    const double* qimag=mxGetPi(prhs[0]);
    const double* radius=mxGetPr(prhs[1]);
    const double* theta=mxGetPr(prhs[2]);
    const double* phi=mxGetPr(prhs[3]);
    const double k=mxGetScalar(prhs[4]);
    const double* alpha=mxGetPr(prhs[5]);
    const bool farfield=nrhs==7 && mxGetScalar(prhs[6])!=0.0;
    const swe_points_cpu::ActiveModes active=
        swe_points_cpu::build_active_modes(N,qreal,qimag);

#ifndef SWE_DISABLE_OPENMP
    #pragma omp parallel
#endif
    {
        swe_points_cpu::Scratch scratch;
#ifndef SWE_DISABLE_OPENMP
        #pragma omp for schedule(dynamic,8)
#endif
        for (int point=0;point<point_count;++point)
            swe_points_cpu::evaluate_one(N,point,radius,theta,phi,k,farfield,alpha,
                qreal,qimag,real_planes.data(),imag_planes.data(),point_count,
                status,scratch,&active);
    }
    for (int component=0;component<6;++component) {
        const size_t offset=static_cast<size_t>(component)*point_count;
        std::copy(real_planes.begin()+offset,real_planes.begin()+offset+point_count,
            output_real[component]);
        std::copy(imag_planes.begin()+offset,imag_planes.begin()+offset+point_count,
            output_imag[component]);
    }
}
