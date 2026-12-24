#pragma once
#include <cmath>
#ifdef __CUDACC__
#define AX_FN __device__ inline
#else
#define AX_FN inline
#endif
namespace axial {
// Scalar-generic translation of axial_csp_contour.m. CUDA and OpenMP use
// identical segments, branch choices, field projections and quadrature.
template<class R> struct Complex {
    R x,y;
    AX_FN Complex(R a=0,R b=0):x(a),y(b){}
    AX_FN Complex operator+(const Complex& b)const{return {x+b.x,y+b.y};}
    AX_FN Complex operator-(const Complex& b)const{return {x-b.x,y-b.y};}
    AX_FN Complex operator-()const{return {-x,-y};}
    AX_FN Complex operator*(const Complex& b)const{return {x*b.x-y*b.y,x*b.y+y*b.x};}
    AX_FN Complex operator/(const Complex& b)const{
        R d=b.x*b.x+b.y*b.y;
        return {(x*b.x+y*b.y)/d,(y*b.x-x*b.y)/d};
    }
};
template<class R> AX_FN Complex<R> root(const Complex<R>& v){
    R m=sqrt(v.x*v.x+v.y*v.y);
    if(v.x>=R(0)){
        R re=sqrt((m+v.x)/R(2));
        if(re==R(0))return {};
        return {re,v.y/(R(2)*re)};
    }
    R im=sqrt((m-v.x)/R(2));
    if(v.y<R(0))im=-im;
    return {v.y/(R(2)*im),im};
}
template<class R> AX_FN Complex<R> wave(const Complex<R>& z){
    R v=exp(z.x);
    return {v*cos(z.y),v*sin(z.y)};
}

template<class R> AX_FN void solve(const double* x,const double* a,
        const double* rad,int nr,const double* ang,int nh,Complex<R>* out,
        int lane=0,int stride=1){
    using C=Complex<R>;
    const C one(1),two(2),three(3),I(0,1),fourpi(12.56637061435917295385);
    const C k(a[0]),eta(a[1]),b(a[2]),amp(a[3]),zf(a[4]),z0(a[5]),rc(a[6]),g(a[7]);
    const C Rho(x[0]),Z(x[1]);
    C h[6];
    for(int j=0;j<8;++j){
        const double* seg=x+11+4*j;
        if(!seg[1])continue;
        C branch(j>=4?-1:1),step(seg[3]),direction(seg[3],-seg[2]);
        C length=direction*C(seg[1]);
        for(int ir=(lane+stride-(j*nr)%stride)%stride;ir<nr;ir+=stride){
            C r=C(seg[0])+length*C(rad[2*ir]),w=step*length*C(rad[2*ir+1]);
            C radic=root(rc*rc+g*r*r),z=z0+r*r/(rc+radic),slope=r/radic;
            C y=z-zf+I*b,F=root(r*r+y*y),u=one/(k*F);
            C q1=u*(I+u),q2=one-I*u,A0=one-q1+y*q2/F;
            C B0=A0+(three*q1-one)*r*(r+slope*y)/(F*F)-slope*r*q2/F;
            C U=amp*A0/F,V=amp*B0/F,W=slope*U;
            C dz=Z-z,lateral=r-branch*Rho,L=root(lateral*lateral+dz*dz);
            C pref=-w*r*wave(-I*k*(L+F-I*b))/fourpi;
            for(int ia=0;ia<nh;++ia){
                C t(ang[2*ia]),e=-I*t*t/k,D=L+e;
                C delta=-e*(two*L+e)/(two*r*Rho),cs=branch+delta,ss=-delta*(two*branch+delta);
                C jac=branch*two*D*(-two*I*t/k)/(Rho*r*root(ss));
                C weight=pref*jac*C(ang[2*ia+1]);
                C fac=weight*(one+I*k*D)/(D*D*D);
                C A=U+(V-U)*ss,B=V+(U-V)*ss;
                C inv=one/(k*D),q=inv*(I+inv);
                C ee=I*k*eta*weight/D,proj=(Rho*cs-r)*U+dz*W;
                C T=ee*(three*q-one)/(D*D),G=ee*(one-q),pr=proj*cs+Rho*V*ss;
                h[0]=h[0]+fac*(dz*A-(Rho-r*cs)*W*cs);
                h[1]=h[1]+fac*(r*W*ss+dz*B);
                h[2]=h[2]+fac*(r*V*cs-Rho*B);
                h[3]=h[3]+G*A+T*pr*(Rho-r*cs);
                h[4]=h[4]-(G*B-T*r*ss*(proj-Rho*V*cs));
                h[5]=h[5]+G*W*cs+T*dz*pr;
            }
        }
    }
    const C c(x[2]),s(x[3]),P(x[7],x[8]),Q(x[9],x[10]);
    out[0]=c*P*h[3]-s*Q*h[4];out[1]=s*P*h[3]+c*Q*h[4];out[2]=P*h[5];
    out[3]=c*Q*h[1]-s*P*h[0];out[4]=s*Q*h[1]+c*P*h[0];out[5]=Q*h[2];
    for(int j=0;j<3;++j){
        int u=(j+1)%3,v=(j+2)%3;
        out[j+6]=two*(C(x[4+u])*out[3+v]-C(x[4+v])*out[3+u]);
    }
}
}
#undef AX_FN
