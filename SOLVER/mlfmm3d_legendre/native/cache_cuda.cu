#include <cuda_runtime.h>
#include <algorithm>
#include "cache_kernel.h"
struct Device {int n,ng,ne;double k,s;size_t keep;double *v=nullptr;int*i=nullptr;size_t*base=nullptr;PairG*c=nullptr;};
template<bool init> __global__ void product(int n,int nc,const double*x,const int*g,const int*off,const int*ptr,const int*adj,const size_t*base,PairG*c,size_t keep,
    const double*r,const double*i,double*y,double*z,double k,double s){int row=blockIdx.x*blockDim.x+threadIdx.x;if(row<n)cache_row<init>(row,n,nc,x,g,off,ptr,adj,base,c,keep,r,i,y,z,k,s);}
extern "C" __declspec(dllexport) void cache_drop(void*handle){Device*d=(Device*)handle;if(!d)return;cudaFree(d->v);cudaFree(d->i);cudaFree(d->c);cudaFree(d->base);delete d;}
extern "C" __declspec(dllexport) int cache_new(void**handle,int n,int ng,int ne,const double*x,const int*g,const int*off,const int*ptr,const int*adj,const size_t*b,double k,double s,double budget,double cap,size_t*kept){
    Device*d=new Device();d->n=n;d->ng=ng;d->ne=ne;d->k=k;d->s=s;
    size_t avail=0,total=0;cudaError_t rc=cudaMemGetInfo(&avail,&total);size_t lim=std::min((size_t)(budget*1048576.),(size_t)(avail*.8));
    size_t ni=n+2ull*(ng+1)+ne,essential=(size_t)n*19*8+ni*4+(n+1ull)*sizeof(size_t);
    if(rc||essential>=lim){delete d;return rc?rc:cudaErrorMemoryAllocation;}
    d->keep=std::min(std::min(b[n],(size_t)(cap*1048576/sizeof(PairG))),(lim-essential)/sizeof(PairG));
    rc=cudaMalloc(&d->v,19ull*n*8);if(!rc)rc=cudaMalloc(&d->i,ni*4);if(!rc)rc=cudaMalloc(&d->base,(n+1ull)*sizeof(size_t));
    if(!rc&&d->keep)rc=cudaMalloc(&d->c,d->keep*sizeof(PairG));
    if(rc){cache_drop(d);return rc;}
    int *o=d->i+n,*p=o+ng+1,*a=p+ng+1;
    #define CP(D,S,N) if(!rc)rc=cudaMemcpy(D,S,N,cudaMemcpyHostToDevice)
    CP(d->v,x,24ull*n);CP(d->i,g,4ull*n);CP(o,off,4ull*(ng+1));CP(p,ptr,4ull*(ng+1));CP(a,adj,4ull*ne);CP(d->base,b,(n+1ull)*sizeof(size_t));
    if(!rc&&d->keep){product<true><<<(n+127)/128,128>>>(n,0,d->v,d->i,o,p,a,d->base,d->c,d->keep,nullptr,nullptr,nullptr,nullptr,k,s);rc=cudaDeviceSynchronize();}
    if(rc){cache_drop(d);return rc;}*handle=d;*kept=d->keep;return 0;
}
extern "C" __declspec(dllexport) int cache_eval(void*handle,int nc,const double*r,const double*i,double*y,double*z){
    Device*d=(Device*)handle;int n=d->n;double*qr=d->v+3ull*n,*qi=qr+4ull*n,*yr=qi+4ull*n,*yi=yr+4ull*n;
    size_t bytes=(size_t)n*nc*8;cudaError_t rc=cudaMemcpy(qr,r,bytes,cudaMemcpyHostToDevice);CP(qi,i,bytes);
    int *o=d->i+n,*p=o+d->ng+1,*a=p+d->ng+1;
    if(!rc){product<false><<<(n+127)/128,128>>>(n,nc,d->v,d->i,o,p,a,d->base,d->c,d->keep,qr,qi,yr,yi,d->k,d->s);rc=cudaGetLastError();}
    if(!rc)rc=cudaMemcpy(y,yr,bytes,cudaMemcpyDeviceToHost);if(!rc)rc=cudaMemcpy(z,yi,bytes,cudaMemcpyDeviceToHost);return rc;
}
