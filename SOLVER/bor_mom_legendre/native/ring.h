#pragma once
#include <cmath>
#ifdef __CUDACC__
#define DRD_RING __host__ __device__ inline
#else
#define DRD_RING inline
#endif
DRD_RING void ring_pair(double d,double r,int m,double sk,double h,const double* t,int n,
                        const double* vw,double* out,int stride) {
    const double pi=3.14159265358979323846;
    const bool tight=d<0.5*h*r;
    double a=1,b=1;
    if(tight){a=d/r;b=asinh(h/a);}
    double s[6]={};
    for(int j=0;j<n;++j){
        double u=t[j],wc=t[j+n],wcc=t[j+2*n],wss=t[j+3*n];
        if(tight && j<8){
            double ph=a*sinh(b*vw[j]),wt=a*b*cosh(b*vw[j])*vw[j+8]/(2*pi);
            u=sin(ph/2);wc=wt*cos(m*ph);wcc=wc*cos(ph);wss=wt*sin(m*ph)*sin(ph);
        }
        double R=hypot(d,2*r*u),re=cos(sk*R)/R,im=-sin(sk*R)/R;
        s[0]+=wc*re;s[1]+=wc*im;s[2]+=wcc*re;s[3]+=wcc*im;s[4]+=wss*re;s[5]+=wss*im;
    }
    for(int j=0;j<6;++j)out[j*stride]=s[j];
}
