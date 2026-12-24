#pragma once
#include <cmath>
#include <cstdint>
#ifdef __CUDACC__
#define MS_HD __host__ __device__ inline
#else
#define MS_HD inline
#endif
namespace m3s {
using U64=std::uint64_t;
constexpr int MG=12, MP=13;
struct V3 { double x,y,z; };
struct GP { double t,w; };
struct Basis { int ax,l,j,sg; };
struct Patch { int g,p,nb,cp,bp; };
struct Job { int a,b,e1,e2,n,flip,gp; U64 out; };
struct Frame { V3 x,u,v; };
struct Params { double u,v,U,V,w; };
struct Z { double re,im; };
MS_HD double dot(V3 a,V3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
MS_HD void axpy(V3& a,double w,V3 b){a.x+=w*b.x;a.y+=w*b.y;a.z+=w*b.z;}
MS_HD void lag(double t,int g,double* l,double* d){
    for(int i=0;i<=g;++i){
        const double xi=-1.+(2.*i)/g; double a=1.,b=0.;
        for(int j=0;j<=g;++j)if(j!=i){
            const double xj=-1.+(2.*j)/g,den=xi-xj,v=(t-xj)/den;
            b=b*v+a/den;a*=v;
        }
        l[i]=a;d[i]=b;
    }
}
MS_HD void leg(double x,int p,double* v){
    v[0]=1.;v[1]=x;for(int j=2;j<=p;++j)v[j]=((2*j-1)*x*v[j-1]-(j-1)*v[j-2])/j;
}
// Piola area factors cancel in these local B columns. Do not divide by the Jacobian.
MS_HD bool local(const Patch& p,const V3* ctrl,const Basis* bs,double u,double v,
                 Frame& f,double* amp,double* div,int stride){
    double lu[MG+1],du[MG+1],lv[MG+1],dv[MG+1];
    lag(u,p.g,lu,du);lag(v,p.g,lv,dv);f=Frame{};
    for(int j=0;j<=p.g;++j){
        V3 x{},xu{};
        for(int i=0;i<=p.g;++i){V3 c=ctrl[p.cp+i+(p.g+1)*j];axpy(x,lu[i],c);axpy(xu,du[i],c);}
        axpy(f.x,lv[j],x);axpy(f.u,lv[j],xu);axpy(f.v,dv[j],x);
    }
    V3 normal{f.u.y*f.v.z-f.u.z*f.v.y,f.u.z*f.v.x-f.u.x*f.v.z,f.u.x*f.v.y-f.u.y*f.v.x};
    double jac2=dot(normal,normal);if(!(jac2>0.)||!(jac2<=1.7976931348623157e308))return false;
    double pu[MP+1],pv[MP+1];leg(u,p.p,pu);leg(v,p.p,pv);
    for(int i=0;i<p.nb;++i){
        Basis b=bs[p.bp+i];const double* z=b.ax?pv:pu;double t=b.ax?v:u;
        double h=b.sg*(b.ax?pu:pv)[b.j],l,dl;
        if(b.l<2){dl=b.l?.5:-.5;l=.5+dl*t;}else{l=z[b.l]-z[b.l-2];dl=(2*b.l-1)*z[b.l-1];}
        amp[i*stride]=l*h;div[i*stride]=dl*h;
    }
    return true;
}
MS_HD void edge_uv(int e,double t,double s,double& u,double& v){
    t=2*t-1;s=2*s-1;
    if(e==1){u=t;v=s;}else if(e==2){u=-s;v=t;}else if(e==3){u=t;v=-s;}else{u=s;v=t;}
}
MS_HD U64 samples(const Job& j){U64 n=j.n;return (j.e1?6ull:4ull)*n*n*n*n;}
// The first two digits are inner Duffy coordinates for self. For an edge
// the first three digits follow ndgrid(a,b,c); then half, zone and radial node.
MS_HD Params parameters(const Job& j,const GP* all,U64 h){
    const GP* g=all+j.gp;const int n=j.n;int i=int(h%n);h/=n;int b=int(h%n);h/=n;
    Params x{};
    if(!j.e1){
        const int side=int(h%4);h/=4;int iu=int(h%n),iv=int(h/n);x.u=g[iu].t;x.v=g[iv].t;
        double s=(1+g[i].t)/2,a=(1+g[b].t)/2;
        double ax=(side==1||side==2)?1.:-1.,ay=(side>=2)?1.:-1.;
        double bx=(side==0||side==1)?1.:-1.,by=(side==1||side==2)?1.:-1.;
        x.U=x.u+s*((1-a)*ax+a*bx-x.u);x.V=x.v+s*((1-a)*ay+a*by-x.v);
        x.w=g[iu].w*g[iv].w*(g[i].w*g[b].w*.25)*s*fabs((ax-x.u)*(by-x.v)-(ay-x.v)*(bx-x.u));
    }else{
        const int c=int(h%n);h/=n;const int half=int(h%2);h/=2;const int zone=int(h%3),l=int(h/3);
        double a=(1+g[i].t)/2,B=(1+g[b].t)/2,C=(1+g[c].t)/2,r=(1+g[l].t)/2;
        double d=zone==0?r:r*B,s1=zone==0?r*B:(zone==1?r:r*C),s2=zone==2?r:r*C;
        double lo=(1-d)*a,hi=lo+d,t1=half?hi:lo,t2=half?lo:hi;
        edge_uv(j.e1,t1,s1,x.u,x.v);edge_uv(j.e2,j.flip?1-t2:t2,s2,x.U,x.V);
        x.w=g[l].w*g[i].w*g[b].w*g[c].w*(1-d)*r*r; // 16 times four [0,1] weights
    }
    return x;
}
MS_HD bool green(const Frame& a,const Frame& b,double w,double k,double sig,Z& G){
    V3 dx{b.x.x-a.x.x,b.x.y-a.x.y,b.x.z-a.x.z};double r=sqrt(dot(dx,dx));
    if(!(r>0.)||!(r<=1.7976931348623157e308))return false;
    double scale=w/(12.566370614359172953850573533118*r);
    G.re=scale*cos(k*r);G.im=-sig*scale*sin(k*r);return true;
}
}
