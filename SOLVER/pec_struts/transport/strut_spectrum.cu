#define STRUT_FN __device__ __forceinline__
#include "spectrum_sum.h"
extern "C" __global__ void sum_beam(int n,int m,const double* x,const double* d,const double* a,const double* b,
                                    double k,double* re,double* im) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) spectrum_point(i,n,m,x,d,a,b,k,re,im);
}
