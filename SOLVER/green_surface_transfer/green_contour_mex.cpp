#define NOMINMAX
#include "mex.h"
#include <algorithm>
#include <omp.h>
#include <stdexcept>
#include <cmath>
#include <windows.h>
#if __has_include(<mpfr.h>)
#define AXIAL_MPFR
#include "mpfr_real.hpp"
#endif
#include "axial_contour.hpp"

#ifdef AXIAL_MPFR
namespace drd_mpfr {
static Api::Unary exponent;
inline Real exp(const Real& x){
    Real r;exponent(r.data(),x.data(),MPFR_RNDN);return r;
}
}
#endif
namespace {
void require(bool ok){if(!ok)throw std::runtime_error("Invalid contour transport.");}
void calculate(mxArray** result,const mxArray** a,int n,int workers,int bits){
    double* out[4];
    int limbs=bits?(bits+52)/53:1;
    for(int k=0;k<4;++k){
        result[k]=mxCreateDoubleMatrix(9*n,limbs,mxREAL);
        out[k]=mxGetPr(result[k]);
    }
    const double *x=mxGetPr(a[0]),*p=mxGetPr(a[1]),*r=mxGetPr(a[2]),*q=mxGetPr(a[3]);
    const int nr=int(mxGetN(a[2])),nh=int(mxGetN(a[3]));
    int failed=0;
    #pragma omp parallel for schedule(static) num_threads(workers) reduction(+:failed)
    for(int j=0;j<n;++j){
        try{
            if(!bits){
                axial::Complex<double> v[9];
                axial::solve(x+43*j,p,r,nr,q,nh,v);
                for(int h=0;h<9;++h){
                    out[0][j+n*h]=v[h].x;out[1][j+n*h]=v[h].y;
                }
            }
#ifdef AXIAL_MPFR
            else{
                axial::Complex<drd_mpfr::Real> v[9];
                axial::solve(x+43*j,p,r,nr,q,nh,v);
                for(int h=0;h<9;++h){
                    drd_mpfr::store_components(v[h].x,out[0],out[2],j+n*h,9*n,limbs);
                    drd_mpfr::store_components(v[h].y,out[1],out[3],j+n*h,9*n,limbs);
                }
            }
#endif
        }catch(...){++failed;}
    }
    require(!failed);
}
}
void mexFunction(int nl,mxArray** out,int n,const mxArray** a){
    try{
        require(nl==4&&n==7&&mxIsChar(a[6]));
        for(int i=0;i<6;++i)require(mxIsDouble(a[i])&&!mxIsSparse(a[i])&&!mxIsComplex(a[i])&&!mxIsEmpty(a[i]));
        require(mxGetM(a[0])==43&&mxGetN(a[0])<=10000000&&mxGetNumberOfElements(a[1])==8);
        for(int i=2;i<=3;++i)require(mxGetM(a[i])==2&&mxGetN(a[i])<=128);
        double b=mxGetScalar(a[4]),w=mxGetScalar(a[5]);
        require((b==0||(b>=53&&b<=65536&&b==floor(b)))&&w>=0&&w<=1024&&floor(w)==w);
        int nt=int(mxGetN(a[0])),workers=std::min(nt,w?int(w):omp_get_max_threads());
        HMODULE pinned{};
        require(GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_PIN|GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
            reinterpret_cast<LPCSTR>(&omp_get_max_threads),&pinned)!=0);
        if(!b){calculate(out,a,nt,workers,0);return;}
#ifdef AXIAL_MPFR
        char* path=mxArrayToString(a[6]);require(path!=nullptr);
        std::string dir(path);mxFree(path);
        drd_mpfr::Api ctx(dir);
        HMODULE m{};
        require(GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS|GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCSTR>(ctx.init2),&m)!=0);
        drd_mpfr::exponent=reinterpret_cast<drd_mpfr::Api::Unary>(GetProcAddress(m,"mpfr_exp"));
        require(drd_mpfr::exponent!=nullptr);
        drd_mpfr::context(ctx,int(b));
        calculate(out,a,nt,workers,int(b));
#else
        throw std::runtime_error("Extended precision requires a rebuild with the MPFR headers and runtime.");
#endif
    }catch(const std::exception& e){mexErrMsgIdAndTxt("Contour:Native","%s",e.what());}
}
