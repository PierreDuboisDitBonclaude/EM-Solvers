#pragma once
#include <math.h>
#ifdef __CUDACC__
#define DRD_HD __host__ __device__
#else
#define DRD_HD
#endif
DRD_HD inline void helmholtz(double dx,double dy,double dz,double k,double sig,double &re,double &im){
    const double r=sqrt(dx*dx+dy*dy+dz*dz);
    if(r==0){re=im=0;return;}
    const double f=0.079577471545947667884/r;
    re=f*cos(k*r);im=-sig*f*sin(k*r);
}
