#pragma once
#include <cmath>
#ifdef __CUDACC__
#define MQ __host__ __device__ inline
#else
#define MQ inline
#endif
// Column-major real/imaginary planes. Rows sharing a box use the same list.
MQ void grouped_row(int r,int n,int cols,const double*x,const int*group,const int*off,const int*ptr,const int*adj,
    const double*qr,const double*qi,double*yr,double*yi,double k,double sign) {
    double ar[4]={},ai[4]={};const int g=group[r];
    for(int e=ptr[g];e<ptr[g+1];++e){const int h=adj[e];
        for(int j=off[h];j<off[h+1];++j){
            double dx=x[r]-x[j],dy=x[r+n]-x[j+n],dz=x[r+2*n]-x[j+2*n],rr=sqrt(dx*dx+dy*dy+dz*dz);
            if(rr==0)continue;
            double scale=0.079577471545947667884/rr;
            double a=cos(k*rr)*scale,b=-sign*sin(k*rr)*scale;
            for(int c=0;c<cols;++c){size_t u=j+(size_t)n*c;ar[c]+=a*qr[u]-b*qi[u];ai[c]+=b*qr[u]+a*qi[u];}
        }
    }
    for(int c=0;c<cols;++c){size_t u=r+(size_t)n*c;yr[u]=ar[c];yi[u]=ai[c];}
}
