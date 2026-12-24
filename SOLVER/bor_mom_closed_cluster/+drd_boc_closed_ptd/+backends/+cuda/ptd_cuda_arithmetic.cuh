#pragma once
#include <cuda_runtime.h>
#include <cmath>
#include "qd_cuda_port.cuh"
#define PTD_DEVICE __device__
#include "../ptd_scaled_arithmetic.hpp"

namespace ptd {
template<> struct Base<double> {
    __device__ static double from(double x){return x;}
    __device__ static double value(double x){return x;}
    __device__ static double shift(double x,int n){return ldexp(x,n);}
    __device__ static double neg(double x){return -x;}
    __device__ static double add(double a,double b){return a+b;}
    __device__ static double mul(double a,double b){return a*b;}
    __device__ static double div(double a,double b){return a/b;}
    __device__ static double sqrt(double a){return ::sqrt(a);}
    __device__ static double sin(double a){return ::sin(a);}
    __device__ static double cos(double a){return ::cos(a);}
    __device__ static double pi(){return 3.14159265358979323846;}
    __device__ static double limb(double a,int j){return j==0?a:0;}
};
template<class M> struct GPUQDBase {
    __device__ static M from(double x){return M(x);}
    __device__ static double value(M x){return qd_gpu::to_double(x);}
    __device__ static M shift(M x,int n){return qd_gpu::ldexp(x,n);}
    __device__ static M neg(M x){return -x;}
    __device__ static M add(M a,M b){return a+b;}
    __device__ static M mul(M a,M b){return a*b;}
    __device__ static M div(M a,M b){return a/b;}
    __device__ static M sqrt(M a){return qd_gpu::sqrt(a);}
    __device__ static M sin(M a){M s,c;qd_gpu::sincos(a,s,c);return s;}
    __device__ static M cos(M a){M s,c;qd_gpu::sincos(a,s,c);return c;}
    __device__ static M pi(){return M::constant_pi();}
};
template<> struct Base<qd_gpu::dd_real>:GPUQDBase<qd_gpu::dd_real> {
    __device__ static double limb(qd_gpu::dd_real a,int j){return j<2?a.x[j]:0;}
};
template<> struct Base<qd_gpu::qd_real>:GPUQDBase<qd_gpu::qd_real> {
    __device__ static double limb(qd_gpu::qd_real a,int j){return j<4?a.x[j]:0;}
};
} // namespace ptd
