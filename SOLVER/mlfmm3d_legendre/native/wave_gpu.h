#pragma once
#include <cstddef>
struct WStencil {int rows,nz;const int *row,*col;const double *val;};
struct WLevel {
    int n,b,t,e;
    const int *row,*src,*tr,*par,*oct,*kids;
    const double *ar,*ai,*sr,*si;
    WStencil ph,th,pt,tt;
};
