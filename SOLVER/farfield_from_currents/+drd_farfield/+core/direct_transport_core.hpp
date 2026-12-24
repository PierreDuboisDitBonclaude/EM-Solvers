#pragma once
#include "direct_transport_arithmetic.hpp"
namespace direct_transport {
template<class R>
DPT_HD void combine_row(const Input* p,Output* o,long long row,long long rows,long long count) {
    Complex<R> sum;
    for(long long j=0;j<count;++j)
        sum=sum+load_complex<R>(p[0],row+rows*j)*load_complex<R>(p[1],j);
    store(sum,o[0],row);
}
template<class R>
DPT_HD void farfield_row(const Input* p,Output* o,long long ti,long long ns,long long nt,bool pattern) {
    Scaled<R> d[3],length2;
    for(int c=0;c<3;++c){d[c]=load_real<R>(p[3],ti+nt*c);length2=length2+d[c]*d[c];}
    Scaled<R> length=root(length2);
    for(int c=0;c<3;++c){d[c]=d[c]/length;store(Complex<R>{d[c],Scaled<R>(0)},o[2],ti+nt*c);}
    Scaled<R> f=load_real<R>(p[4],0),k=load_real<R>(p[5],0),mu=load_real<R>(p[6],0);
    Scaled<R> eta=load_real<R>(p[7],0),r=load_real<R>(p[8],0);
    Complex<R> factor{Scaled<R>(0),-(f*mu/Scaled<R>(2))};
    if(!pattern)factor=factor*(Scaled<R>(1)/r)*cis(-(k*r));
    Complex<R> sum[3];
    for(long long si=0;si<ns;++si){
        Scaled<R> dot;
        for(int c=0;c<3;++c)dot=dot+d[c]*load_real<R>(p[0],si+ns*c);
        Complex<R> phase=cis(k*dot);
        Scaled<R> area=load_real<R>(p[2],si);
        for(int c=0;c<3;++c)sum[c]=sum[c]+phase*(load_complex<R>(p[1],si+ns*c)*area);
    }
    Complex<R> radial;
    for(int c=0;c<3;++c)radial=radial+sum[c]*d[c];
    Complex<R> electric[3];
    for(int c=0;c<3;++c){
        electric[c]=factor*(sum[c]-radial*d[c]);store(electric[c],o[0],ti+nt*c);
    }
    for(int c=0;c<3;++c){
        int a=(c+1)%3,b=(c+2)%3;
        Complex<R> h=(electric[b]*d[a]-electric[a]*d[b])*(Scaled<R>(1)/eta);
        store(h,o[1],ti+nt*c);
    }
}
}
