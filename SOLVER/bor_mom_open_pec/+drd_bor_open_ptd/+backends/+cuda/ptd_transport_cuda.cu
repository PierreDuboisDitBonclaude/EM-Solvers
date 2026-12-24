#include "ptd_cuda_arithmetic.cuh"
#include "../../+core/ptd_precision_physical_core.hpp"
#include <cstdio>

namespace ptd {
// One library sincos evaluation per phase; keep the independent scaled range.
template<class M> __device__ C<Scaled<M>> qd_phase(Scaled<M> a) {
    if(a.e < -300)return {Scaled<M>(1),a};
    M s,c;qd_gpu::sincos(Base<M>::shift(a.m,int(a.e)),s,c);
    return {Scaled<M>(c,0),Scaled<M>(s,0)};
}
template<> __device__ C<Scaled<qd_gpu::dd_real>> cis(Scaled<qd_gpu::dd_real> a){return qd_phase(a);}
template<> __device__ C<Scaled<qd_gpu::qd_real>> cis(Scaled<qd_gpu::qd_real> a){return qd_phase(a);}
}

template<class R> __global__ void prepare_kernel(ptd::Input<R> in,ptd::Prepared<R>*out,int*status){
    long long si=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(si<in.ns&&!ptd::prepare(in,si,out[si]))atomicMax(status,1);
}
template<class R> __global__ void evaluate_kernel(ptd::Input<R> in,const ptd::Prepared<R>*src,
    double*e,double*h,int limbs,int*status){
    long long ti=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(ti<in.nt&&*status==0){int s=ptd::evaluate(in,src,ti,e,h,limbs);if(s)atomicMax(status,s);}
}
template<class T> struct Buffer {
    T*p=nullptr;
    ~Buffer(){if(p)cudaFree(p);}
    cudaError_t allocate(size_t n){return cudaMalloc((void**)&p,n*sizeof(T));}
};
template<class M> int run(const double*data,const double*cfg,double*e,double*h,char*err,int cap){
    using R=ptd::Scaled<M>;
    size_t rows=(size_t)(22*cfg[0]+3*cfg[1]+7),din=rows*(size_t)(4*cfg[2]);
    size_t dout=(size_t)(3*cfg[1]*(4*cfg[3]));
    Buffer<double>d,c,ec,hc;Buffer<ptd::Prepared<R>>prepared;Buffer<int>status;
    cudaError_t code=cudaSetDevice(0);
    #define CHECK(CALL) if(code==cudaSuccess)code=(CALL)
    CHECK(d.allocate(din));CHECK(c.allocate(18));CHECK(ec.allocate(dout));CHECK(hc.allocate(dout));
    CHECK(prepared.allocate((size_t)cfg[0]));CHECK(status.allocate(1));
    CHECK(cudaMemcpy(d.p,data,din*sizeof(double),cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(c.p,cfg,18*sizeof(double),cudaMemcpyHostToDevice));
    CHECK(cudaMemset(status.p,0,sizeof(int)));CHECK(cudaMemset(ec.p,0,dout*sizeof(double)));
    CHECK(cudaMemset(hc.p,0,dout*sizeof(double)));
    if(code==cudaSuccess){
        ptd::Input<R>in{d.p,(long long)rows,(long long)cfg[0],(long long)cfg[1],(int)cfg[2],c.p+7};
        prepare_kernel<R><<<((int)cfg[0]+63)/64,64>>>(in,prepared.p,status.p);
        code=cudaGetLastError();
        if(code==cudaSuccess&&cfg[1]>0){
            evaluate_kernel<R><<<((int)cfg[1]+63)/64,64>>>(in,prepared.p,ec.p,hc.p,(int)cfg[3],status.p);
            code=cudaGetLastError();
        }
        CHECK(cudaDeviceSynchronize());
    }
    int physical=0;
    CHECK(cudaMemcpy(&physical,status.p,sizeof(int),cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(e,ec.p,dout*sizeof(double),cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h,hc.p,dout*sizeof(double),cudaMemcpyDeviceToHost));
    #undef CHECK
    if(code!=cudaSuccess){std::snprintf(err,cap,"%s",cudaGetErrorString(code));return 100;}
    return physical;
}
extern "C" __declspec(dllexport) int ptd_transport_cuda_run_v2(const double*data,const double*cfg,
    double*e,double*h,char*err,int cap){
    if((int)cfg[4]==1||(int)cfg[4]==2)return run<double>(data,cfg,e,h,err,cap);
    if((int)cfg[4]==3)return run<qd_gpu::dd_real>(data,cfg,e,h,err,cap);
    if((int)cfg[4]==4)return run<qd_gpu::qd_real>(data,cfg,e,h,err,cap);
    return 5;
}
