#include <cuda_runtime.h>
#include "interactions.h"
__global__ void products(int n,int nc,const double*x,const int*g,const int*o,const int*p,const int*a,const double*r,const double*i,double*yr,double*yi,double k,double s){
    int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<n)grouped_row(t,n,nc,x,g,o,p,a,r,i,yr,yi,k,s);
}
extern "C" __declspec(dllexport) int grouped(int n,int nc,int ng,int ne,const double*x,const int*g,const int*o,const int*p,const int*a,
    const double*r,const double*i,double*yr,double*yi,double k,double s,double mb){
    size_t cnt=(size_t)n*nc,bx=(3ull*n+4*cnt)*8,bi=((size_t)n+2ull*(ng+1)+ne)*4,avail=0,total=0;
    cudaError_t rc=cudaMemGetInfo(&avail,&total);if(rc)return rc;if(bx+bi>mb*1048576.||bx+bi>.85*avail)return cudaErrorMemoryAllocation;
    double *v=nullptr;int *t=nullptr;rc=cudaMalloc(&v,bx);if(rc)return rc;rc=cudaMalloc(&t,bi);if(rc){cudaFree(v);return rc;}
    int *off=t+n,*ptr=off+ng+1,*adj=ptr+ng+1;double *qr=v+3ull*n,*qi=qr+cnt,*y=qi+cnt,*z=y+cnt;
    #define CP(D,S,N) if(!rc)rc=cudaMemcpy(D,S,N,cudaMemcpyHostToDevice)
    CP(v,x,24ull*n);CP(t,g,4ull*n);CP(off,o,4ull*(ng+1));CP(ptr,p,4ull*(ng+1));CP(adj,a,4ull*ne);CP(qr,r,8*cnt);CP(qi,i,8*cnt);
    if(!rc){products<<<(n+127)/128,128>>>(n,nc,v,t,off,ptr,adj,qr,qi,y,z,k,s);rc=cudaGetLastError();}
    if(!rc)rc=cudaMemcpy(yr,y,8*cnt,cudaMemcpyDeviceToHost);if(!rc)rc=cudaMemcpy(yi,z,8*cnt,cudaMemcpyDeviceToHost);
    cudaFree(t);cudaFree(v);return rc;
}
