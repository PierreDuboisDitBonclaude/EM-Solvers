#include "mex.h"
#include "ptd_native_arithmetic.hpp"
#include "../../+core/ptd_precision_physical_core.hpp"
#include <omp.h>
#include <vector>
#include <string>
#include <memory>

#ifndef _OPENMP
#error The native PTD backend must be compiled with OpenMP enabled.
#endif

void pin_openmp_runtime() {
#ifdef _MSC_VER
    // clear mex can unload VCOMP while its worker pool still executes there.
    HMODULE runtime{};
    if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
            GET_MODULE_HANDLE_EX_FLAG_PIN,
            reinterpret_cast<LPCSTR>(&omp_get_num_threads), &runtime))
        throw std::runtime_error("Could not pin the OpenMP runtime for host lifetime.");
#endif
}

template<class R> void release_local_cache() {}
template<> void release_local_cache<drd_mpfr::R>() {
    drd_mpfr::a->free_cache(MPFR_FREE_LOCAL_CACHE);
}

template<class R> int run(const double* data,long long rows,const double* cfg,double* ec,double* hc,int& actual_workers){
    ptd::Input<R> in{data,rows,(long long)cfg[0],(long long)cfg[1],(int)cfg[2],cfg+7};
    std::vector<ptd::Prepared<R>> prepared(in.ns);
    int workers=cfg[6]>0?(int)cfg[6]:omp_get_max_threads();
    int status=0;
    #pragma omp parallel num_threads(workers)
    {
        int local_status=0;
        #pragma omp for schedule(static)
        for(long long si=0;si<in.ns;++si){if(!ptd::prepare(in,si,prepared[si]))local_status=1;}
        release_local_cache<R>();
        #pragma omp critical(ptd_transport_status)
        { if(local_status>status)status=local_status; }
    }
    if(status)return status;
    #pragma omp parallel num_threads(workers)
    {
        int local_status=0;
        #pragma omp single
        actual_workers=omp_get_num_threads();
        #pragma omp for schedule(static)
        for(long long ti=0;ti<in.nt;++ti){
            int code=ptd::evaluate(in,prepared.data(),ti,ec,hc,(int)cfg[3]);
            if(code>local_status)local_status=code;
        }
        // This must run on each participating thread, not in a later team.
        release_local_cache<R>();
        #pragma omp critical(ptd_transport_status)
        { if(local_status>status)status=local_status; }
    }
    return status;
}

void mexFunction(int nl,mxArray**pl,int nr,const mxArray**pr){
    if(nr!=3||(nl!=2&&nl!=3)||!mxIsDouble(pr[0])||mxIsComplex(pr[0])||mxIsSparse(pr[0])||
        !mxIsDouble(pr[1])||mxGetNumberOfElements(pr[1])!=18||!mxIsChar(pr[2]))
        mexErrMsgIdAndTxt("ptd_shore_yaghjian:NativeInput","Invalid transport call.");
    const double*cfg=mxGetPr(pr[1]);long long rows=mxGetM(pr[0]);
    if(rows!=22*cfg[0]+3*cfg[1]+7||mxGetN(pr[0])!=4*cfg[2])
        mexErrMsgIdAndTxt("ptd_shore_yaghjian:NativeInput","Invalid transport dimensions.");
    pl[0]=mxCreateDoubleMatrix((mwSize)(3*cfg[1]),(mwSize)(4*cfg[3]),mxREAL);
    pl[1]=mxCreateDoubleMatrix((mwSize)(3*cfg[1]),(mwSize)(4*cfg[3]),mxREAL);
    int status=0,actual_workers=0;std::string failure;
    try{
        pin_openmp_runtime();
        const double*d=mxGetPr(pr[0]);double*e=mxGetPr(pl[0]);double*h=mxGetPr(pl[1]);
        switch((int)cfg[4]){
        case 1:case 2:status=run<ptd::Scaled<double>>(d,rows,cfg,e,h,actual_workers);break;
        case 3:status=run<ptd::Scaled<dd_real>>(d,rows,cfg,e,h,actual_workers);break;
        case 4:status=run<ptd::Scaled<qd_real>>(d,rows,cfg,e,h,actual_workers);break;
        case 5:{
            char*path=mxArrayToString(pr[2]);std::string runtime(path?path:"");mxFree(path);
            drd_mpfr::Api api(runtime);drd_mpfr::context(api,(mpfr_prec_t)cfg[5]);
            status=run<drd_mpfr::R>(d,rows,cfg,e,h,actual_workers);break;
        }
        default:failure="Unknown precision.";
        }
    }catch(const std::exception&ex){failure=ex.what();}
    if(nl==3)pl[2]=mxCreateDoubleScalar(actual_workers);
    if(!failure.empty())mexErrMsgIdAndTxt("ptd_shore_yaghjian:NativeFailure","%s",failure.c_str());
    if(status==1)mexErrMsgIdAndTxt("ptd_shore_yaghjian:Direction","Zero direction vector.");
    if(status==2)mexErrMsgIdAndTxt("ptd_shore_yaghjian:PhysicalScalar","Impedance, radius and regularization must be positive.");
    if(status==3)mexErrMsgIdAndTxt("ptd_shore_yaghjian:CoincidentPoints","PTD source and target coincide.");
    if(status==4)mexErrMsgIdAndTxt("ptd_shore_yaghjian:PhaseRange","Non-MPFR phase magnitude must be below 2^45.");
}
