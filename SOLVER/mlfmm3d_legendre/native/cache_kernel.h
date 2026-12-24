#pragma once
#include <cmath>
#include <cstddef>
#ifdef __CUDACC__
#define CG __host__ __device__ inline
#else
#define CG inline
#endif
struct PairG {double re, im;};
CG PairG cache_green(const double*x,int n,int r,int j,double k,double sig){
    double dx=x[r]-x[j],dy=x[r+n]-x[j+n],dz=x[r+2*n]-x[j+2*n],d=sqrt(dx*dx+dy*dy+dz*dz);
    if(d==0)return {0.,0.};double v=.079577471545947667884/d;return {cos(k*d)*v,-sig*sin(k*d)*v};
}
template<bool init> CG void cache_row(int r,int n,int nc,const double*x,const int*g,const int*off,const int*ptr,const int*adj,
    const size_t*base,PairG*cache,size_t keep,const double*qr,const double*qi,double*yr,double*yi,double k,double s){
    size_t u=base[r];if(init&&u>=keep)return;double ar[4]={},ai[4]={};int t=g[r];
    for(int e=ptr[t];e<ptr[t+1];++e){int h=adj[e];for(int j=off[h];j<off[h+1];++j,++u){
        if(init){if(u>=keep)return;cache[u]=cache_green(x,n,r,j,k,s);continue;}
        PairG z=u<keep?cache[u]:cache_green(x,n,r,j,k,s);
        for(int c=0;c<nc;++c){size_t v=j+(size_t)n*c;ar[c]+=z.re*qr[v]-z.im*qi[v];ai[c]+=z.im*qr[v]+z.re*qi[v];}
    }}
    if(!init)for(int c=0;c<nc;++c){size_t v=r+(size_t)n*c;yr[v]=ar[c];yi[v]=ai[c];}
}
