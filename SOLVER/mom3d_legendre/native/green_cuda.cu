#include <cuda_runtime.h>
#include "kernel.h"
__global__ void green(int n,int m,const double *x,const double *y,double k,double s,double *z){
    int a=blockIdx.x*blockDim.x+threadIdx.x;if(a>=n*m)return;int i=a%n,j=a/n;
    helmholtz(x[i]-y[j],x[i+n]-y[j+m],x[i+2*n]-y[j+2*m],k,s,z[a],z[(size_t)n*m+a]);
}
extern "C" __declspec(dllexport) int mom3d_transfer(int n,int m,const double*x,const double*y,double k,double s,double*re,double*im,double mb){
    size_t a=3ull*n,b=3ull*m,c=(size_t)n*m,bytes=sizeof(double)*(a+b+2*c);double *p=nullptr;
    size_t avail=0,total=0;cudaError_t rc=cudaMemGetInfo(&avail,&total);if(rc)return rc;
    if(bytes>mb*1048576.||bytes>avail*.85)return cudaErrorMemoryAllocation;
    rc=cudaMalloc(&p,bytes);if(rc)return rc;
    rc=cudaMemcpy(p,x,a*8,cudaMemcpyHostToDevice);if(!rc)rc=cudaMemcpy(p+a,y,b*8,cudaMemcpyHostToDevice);
    if(!rc){green<<<(c+255)/256,256>>>(n,m,p,p+a,k,s,p+a+b);rc=cudaGetLastError();}
    if(!rc)rc=cudaMemcpy(re,p+a+b,c*8,cudaMemcpyDeviceToHost);
    if(!rc)rc=cudaMemcpy(im,p+a+b+c,c*8,cudaMemcpyDeviceToHost);
    cudaFree(p);return rc;
}
