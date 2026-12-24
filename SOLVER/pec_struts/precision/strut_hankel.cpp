// Hankel-2 of a signed integer order for real positive arguments in limb format.
#include "mex.h"
#include <mpfr.h>
#include <cmath>
#ifdef STRUT_OCTAVE_MEX_ABI
extern "C" const int __octave_mex_soversion__ = STRUT_OCTAVE_MEX_ABI;
#endif
void mexFunction(int nl,mxArray **out,int nr,const mxArray **in) {
    if(nl!=1||nr!=3||!mxIsDouble(in[2])||mxIsComplex(in[2])) mexErrMsgTxt("Expected order, precision, real limb array.");
    const int m=(int)mxGetScalar(in[0]), p=(int)mxGetScalar(in[1]), l=(p+52)/53;
    if(p<53||p>4096||mxGetN(in[2])!=(size_t)(4*l)) mexErrMsgTxt("Invalid precision/shape.");
    const size_t n=mxGetM(in[2]); const double *src=mxGetPr(in[2]);out[0]=mxCreateDoubleMatrix(n,4*l,mxREAL);
    double *dst=mxGetPr(out[0]);mpfr_t x,y,tmp;mpfr_inits2(p+64,x,y,tmp,(mpfr_ptr)0);
    for(size_t i=0;i<n;++i) {
        mpfr_set_zero(x,1);
        for(int j=l-1;j>=0;--j) {
            mpfr_set_d(tmp,src[i+n*j],MPFR_RNDN);mpfr_mul_2si(tmp,tmp,(long)src[i+n*(2*l+j)],MPFR_RNDN);mpfr_add(x,x,tmp,MPFR_RNDN);
        }
        for(int h=0;h<2;++h) {
            if(h==0) mpfr_jn(y,m,x,MPFR_RNDN);else {mpfr_yn(y,m,x,MPFR_RNDN);mpfr_neg(y,y,MPFR_RNDN);}
            if(!mpfr_number_p(y)) {mpfr_clears(x,y,tmp,(mpfr_ptr)0);mexErrMsgTxt("Hankel argument outside domain.");}
            for(int j=0;j<l&&!mpfr_zero_p(y);++j) {
                long e;double a=mpfr_get_d_2exp(&e,y,MPFR_RNDN);dst[i+n*(h*l+j)]=a;dst[i+n*((2+h)*l+j)]=(double)e;
                mpfr_set_d(tmp,a,MPFR_RNDN);mpfr_mul_2si(tmp,tmp,e,MPFR_RNDN);mpfr_sub(y,y,tmp,MPFR_RNDN);
            }
        }
    }
    mpfr_clears(x,y,tmp,(mpfr_ptr)0);
}
