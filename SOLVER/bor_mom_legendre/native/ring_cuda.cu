#include <cuda_runtime.h>
#include "ring.h"
__global__ void run(int N,const double* d,const double* r,int m,double sk,double h,
                    int n,const double* t,const double* v,double* out){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<N)ring_pair(d[i],r[i],m,sk,h,t,n,v,out+i,N);
}
extern "C" __declspec(dllexport) int legendre_ring_cuda(int N,const double* d,const double* r,
        const double* p,int n,const double* t,const double* v,double* out){
    double* buf=nullptr;const size_t bytes=sizeof(double);
    cudaError_t ec=cudaMalloc(&buf,(size_t(8)*N+4*n+16)*bytes);
    if(ec!=cudaSuccess)return (int)ec;
    double *rr=buf+N,*tt=rr+N,*vv=tt+4*n,*y=vv+16;
    if((ec=cudaMemcpy(buf,d,N*bytes,cudaMemcpyHostToDevice))==cudaSuccess &&
       (ec=cudaMemcpy(rr,r,N*bytes,cudaMemcpyHostToDevice))==cudaSuccess &&
       (ec=cudaMemcpy(tt,t,4*n*bytes,cudaMemcpyHostToDevice))==cudaSuccess &&
       (ec=cudaMemcpy(vv,v,16*bytes,cudaMemcpyHostToDevice))==cudaSuccess){
        run<<<(N+127)/128,128>>>(N,buf,rr,(int)p[0],p[1],p[2],n,tt,vv,y);
        ec=cudaGetLastError();
        if(ec==cudaSuccess)ec=cudaMemcpy(out,y,size_t(6)*N*bytes,cudaMemcpyDeviceToHost);
    }
    cudaFree(buf);return (int)ec;
}
