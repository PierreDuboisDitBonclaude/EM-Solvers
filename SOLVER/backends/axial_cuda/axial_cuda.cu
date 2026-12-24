// CUDA implementations of axial_csp_contour.m and
// farfield_rotational_bessel.m. No hidden mode selection on device.
#include <cuda_runtime.h>
#include <type_traits>
#include "../../green_surface_transfer/axial_contour.hpp"
#include "axial_expansion.cuh"
using C=axial::Complex<double>;
#ifdef AXIAL_GREEN
__global__ void contour(const double* x,const double* p,const double* r,int nr,
                        const double* q,int nq,int n,double* re,double* im){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n)return;
    C v[9];
    axial::solve(x+43*i,p,r,nr,q,nq,v);
    for(int j=0;j<9;++j){re[i+n*j]=v[j].x;im[i+n*j]=v[j].y;}
}
#else
__global__ void bessel(const double* rings,int nr,const double* xyz,double k,double* re,double* im){
    __shared__ double sums[6][128];
    int i=blockIdx.x,t=threadIdx.x;
    double x=xyz[3*i],y=xyz[3*i+1],z=xyz[3*i+2],rho=hypot(x,y);
    double c=rho?x/rho:1,s=rho?y/rho:0;
    C X,Y,Z;
    for(int j=t;j<nr;j+=128){
        const double* v=rings+15*j;
        double a=k*rho*v[0],sn,cs;
        sincos(k*z*v[1],&sn,&cs);
        double b0=j0(a),b1=j1(a);
        double b2=a<1e-3?a*a*(.125-a*a/96.):2*b1/a-b0;
        C A((b0-b2)*.5),B(0,(b0+b2)*.5),W(v[2]*cs,v[2]*sn);
        for(int h=0;h<2;++h){
            const double* u=v+3+6*h;
            double m=h?1:-1;
            C Jx(u[0],u[3]),Jy(u[1],u[4]),Jz(u[2],u[5]);
            C phase=W*C(c,m*s);
            X=X+phase*(A*Jx-C(m)*B*Jy);
            Y=Y+phase*(C(m)*B*Jx+A*Jy);
            Z=Z+phase*C(0,b1)*Jz;
        }
    }
    C U=C(c)*X-C(s)*Y,V=C(s)*X+C(c)*Y;
    sums[0][t]=U.x;sums[1][t]=V.x;sums[2][t]=Z.x;
    sums[3][t]=U.y;sums[4][t]=V.y;sums[5][t]=Z.y;
    __syncthreads();
    for(int span=64;span;span>>=1){
        if(t<span)for(int j=0;j<6;++j)sums[j][t]+=sums[j][t+span];
        __syncthreads();
    }
    if(t<3){re[3*i+t]=sums[t][0];im[3*i+t]=sums[3+t][0];}
}
#endif

// Arguments use contiguous column-major arrays. Outputs follow the input
// index order, not the execution order of GPU blocks.
extern "C" __declspec(dllexport) int project_axial(const double* x,int n,const double* p,
        int np,const double* r,int nr,const double* q,int nq,double* re,double* im){
#ifdef AXIAL_GREEN
    size_t nx=43ull*n,na=8,nb=2ull*nr,nc=2ull*nq,ny=9ull*n;
#else
    size_t nx=15ull*n,na=3ull*np,nb=0,nc=0,ny=3ull*np;
#endif
    double *d=nullptr;
    auto err=cudaMalloc(&d,(nx+na+nb+nc+2*ny)*sizeof(double));
    if(err!=cudaSuccess)return int(err);
    double *a=d+nx,*b=a+na,*c=b+nb,*u=c+nc,*v=u+ny;
    err=cudaMemcpy(d,x,nx*sizeof(double),cudaMemcpyHostToDevice);
    if(!err)err=cudaMemcpy(a,p,na*sizeof(double),cudaMemcpyHostToDevice);
#ifdef AXIAL_GREEN
    if(!err)err=cudaMemcpy(b,r,nb*sizeof(double),cudaMemcpyHostToDevice);
    if(!err)err=cudaMemcpy(c,q,nc*sizeof(double),cudaMemcpyHostToDevice);
    if(!err)contour<<<(n+63)/64,64>>>(d,a,b,nr,c,nq,n,u,v);
#else
    if(!err)bessel<<<np,128>>>(d,n,a,*r,u,v);
#endif
    if(!err)err=cudaGetLastError();
    if(!err)err=cudaMemcpy(re,u,ny*sizeof(double),cudaMemcpyDeviceToHost);
    if(!err)err=cudaMemcpy(im,v,ny*sizeof(double),cudaMemcpyDeviceToHost);
    cudaFree(d);
    return int(err);
}
