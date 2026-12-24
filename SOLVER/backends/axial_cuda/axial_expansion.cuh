#pragma once
#include "../../green_surface_transfer/+drd_green/+core/green_scaled_arithmetic.hpp"

// Reuse the Green CUDA scaled mantissa and its error-free product/sum.
// These overloads let the contour run the very same equations as OpenMP.
namespace drd_green_scaled {
template<class T> __device__ bool operator<(const Scaled<T>& x,const Scaled<T>& y){
    return Ops<T>::value((x-y).m)<0;
}
template<class T> __device__ bool operator>=(const Scaled<T>& x,const Scaled<T>& y){
    return !(x<y);
}
template<class T> __device__ bool operator==(const Scaled<T>& x,const Scaled<T>& y){
    return x.e==y.e&&x.m==y.m;
}
template<class T> __device__ __noinline__ Scaled<T> sqrt(const Scaled<T>& x){return root(x);}
template<class T> __device__ __noinline__ Scaled<T> cos(const Scaled<T>& x){return cis(x).r;}
template<class T> __device__ __noinline__ Scaled<T> sin(const Scaled<T>& x){return cis(x).i;}
template<class T> __device__ __noinline__ Scaled<T> exp(const Scaled<T>& x){
    using R=Scaled<T>;
    if(x.zero())return R(1);
    if(x.e>30)return R(NAN);
    if(x.e < -53*Ops<T>::count()-2)return R(1);
    double v=ldexp(Ops<T>::value(x.m),int(x.e));
    long long n=llrint(v/0.693147180559945309);
    if constexpr(std::is_same_v<T,double>)
        return R(::exp(v-n*0.693147180559945309),n);
    else{
        const double ln[4]={0.693147180559945309,2.319046813846299558e-17,
            5.707708438416212066e-34,-3.582432210601811424e-50};
        T log2;
        for(int j=0;j<Ops<T>::count();++j)log2.x[j]=ln[j];
        T t=Ops<T>::shift(x.m,int(x.e))-T(double(n))*log2;
        T a(1),y(1);
        #pragma unroll 1
        for(int j=1;j<=16+9*Ops<T>::count();++j){a=a*t/T(double(j));y=y+a;}
        return R(y,n);
    }
}
}
namespace extended {
namespace gs=drd_green_scaled;
template<class T> using R=gs::Scaled<T>;
template<class T> using C=axial::Complex<R<T>>;
constexpr int lanes=64;
template<class T> __device__ C<T> reduce(C<T> val){
    // One scratch plane per component, independent of the number of rings.
    __shared__ double mem[lanes*sizeof(C<T>)/sizeof(double)];
    C<T>* s=reinterpret_cast<C<T>*>(mem);
    int k=threadIdx.x;
    __syncthreads();
    s[k]=val;
    for(int h=lanes/2;h;h/=2){
        __syncthreads();
        if(k<h)s[k]=s[k]+s[k+h];
    }
    __syncthreads();
    return s[0];
}
template<class T> __device__ void put(gs::Output& output,int index,C<T> v){
    gs::store_real(v.x,output,index);gs::store_real(v.y,output,index,true);
}
#ifdef AXIAL_GREEN
template<class T> __global__ void contour(const double* x,const double* p,
        const double* r,int nr,const double* q,int nq,int n,gs::Output out){
    int i=blockIdx.x;
    C<T> v[9];
    axial::solve(x+43*i,p,r,nr,q,nq,v,threadIdx.x,lanes);
    #pragma unroll 1
    for(int j=0;j<9;++j){
        auto a=reduce<T>(v[j]);
        if(threadIdx.x==0)put<T>(out,i+n*j,a);
    }
}
#else
template<class T> struct Ring{R<T> r,z;C<T> j[2][3];};
template<class T> __global__ void coefficients(gs::Input in,const double* offsets,int ns,int nr,Ring<T>* rings){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=nr)return;
    using S=R<T>;using Z=C<T>;
    Ring<T> g;
    for(int j=int(offsets[i]);j<int(offsets[i+1]);++j){
        auto read=[&](int k){return gs::load_real<T>(in,j+k*ns);};
        S x=read(0),y=read(1),w=read(6);
        g.z=read(2);g.r=gs::root(x*x+y*y);
        S c=x/g.r,s=y/g.r;
        Z a[3];
        for(int k=0;k<3;++k)a[k]=Z(read(k+3),gs::load_real<T>(in,j+(k+3)*ns,true));
        Z u=a[0]*Z(c)+a[1]*Z(s),v=a[1]*Z(c)-a[0]*Z(s);
        for(int h=0;h<2;++h){
            Z phase(c*w,(h?-s:s)*w);
            g.j[h][0]=g.j[h][0]+phase*u;
            g.j[h][1]=g.j[h][1]+phase*v;
            g.j[h][2]=g.j[h][2]+phase*a[2];
        }
    }
    rings[i]=g;
}
template<class T> __device__ __noinline__ R<T> hankel(int m,R<T> x,R<T> c,R<T> s){
    using S=R<T>;
    S a(1),p(1),q(0);
    int count=gs::Ops<T>::count();
    #pragma unroll 1
    for(int j=1;j<=(count==4?160:count==2?56:24);++j){
        a=a*S(4*m*m-(2*j-1)*(2*j-1))/(S(8*j)*x);
        if(j&2){if(j&1)q=q-a;else p=p-a;}
        else{if(j&1)q=q+a;else p=p+a;}
    }
    S pi(gs::Ops<T>::pi2(),1);
    return (p*c-q*s)/gs::root(pi*x);
}
template<class T> __device__ __noinline__ void bessel012(R<T> x,R<T>& j0,R<T>& j1,R<T>& j2){
    using S=R<T>;
    if(x.zero()){j0=S(1);j1=j2=S();return;}
    if(x>=S(96)){
        auto z=gs::cis(x);
        S c=z.r+z.i,s=z.i-z.r;
        j0=hankel<T>(0,x,c,s);j1=hankel<T>(1,x,s,-c);j2=S(2)*j1/x-j0;
        return;
    }
    // Miller descent normalised by J0 + 2 sum J_{2n} = 1.
    int n=int(ceil(ldexp(gs::Ops<T>::value(x.m),int(x.e))));
    int order=2*n+40*gs::Ops<T>::count();
    S t(1),next,even;
    #pragma unroll 1
    for(int j=order;j>=1;--j){
        if(!(j&1))even=even+t;
        S prev=S(2*j)*t/x-next;
        if(j==2)j2=t;
        next=t;t=prev;
    }
    S norm=t+S(2)*even;
    j0=t/norm;j1=next/norm;j2=j2/norm;
}
template<class T> __device__ C<T> wave(R<T> x){
    auto z=gs::cis(x);return {z.r,z.i};
}
template<class T> __global__ void radiation(gs::Input in,int ns,int nt,const Ring<T>* rings,int nr,
                                          bool pattern,gs::Output out){
    using S=R<T>;using Z=C<T>;
    int i=blockIdx.x;
    auto read=[&](int j){return gs::load_real<T>(in,7*ns+j);};
    S x=read(i),y=read(i+nt),z=read(i+2*nt);
    S len=gs::root(x*x+y*y+z*z);
    x=x/len;y=y/len;z=z/len;
    S xy=gs::root(x*x+y*y),c(1),s,k=read(3*nt);
    if(!xy.zero()){c=x/xy;s=y/xy;}
    Z X,Y,V;
    #pragma unroll 1
    for(int j=threadIdx.x;j<nr;j+=lanes){
        const auto& g=rings[j];
        S j0,j1,j2;
        bessel012<T>(k*xy*g.r,j0,j1,j2);
        S a=(j0-j2)*S(.5),b=(j0+j2)*S(.5);
        Z W=wave<T>(k*z*g.z);
        for(int h=0;h<2;++h){
            const auto& v=g.j[h];
            Z B(0,h?b:-b),F=W*Z(c,h?s:-s);
            X=X+F*(v[0]*Z(a)-B*v[1]);
            Y=Y+F*(B*v[0]+v[1]*Z(a));
            V=V+F*Z(0,j1)*v[2];
        }
    }
    X=reduce<T>(X);Y=reduce<T>(Y);V=reduce<T>(V);
    if(threadIdx.x)return;
    S f=read(3*nt+1),mu=read(3*nt+2),eta=read(3*nt+3);
    Z gain(0,-f*mu*S(.5));
    if(!pattern){S r=read(3*nt+4);gain=gain*wave<T>(-k*r)*Z(S(1)/r);}
    Z u=X*Z(c)-Y*Z(s),v=X*Z(s)+Y*Z(c),d=u*Z(x)+v*Z(y)+V*Z(z);
    Z ex=gain*(u-d*Z(x)),ey=gain*(v-d*Z(y)),ez=gain*(V-d*Z(z)),inv(S(1)/eta);
    put<T>(out,i,ex);put<T>(out,i+nt,ey);put<T>(out,i+2*nt,ez);
    put<T>(out,i+3*nt,(ez*Z(y)-ey*Z(z))*inv);
    put<T>(out,i+4*nt,(ex*Z(z)-ez*Z(x))*inv);
    put<T>(out,i+5*nt,(ey*Z(x)-ex*Z(y))*inv);
    put<T>(out,i+6*nt,Z(x));put<T>(out,i+7*nt,Z(y));put<T>(out,i+8*nt,Z(z));
}
#endif

template<class T> int project(const double* x,int n,const double* p,int np,
        const double* r,int nr,const double* q,int nq,int L,double** dst){
#ifdef AXIAL_GREEN
    size_t nx=43ull*n,na=8,nb=2ull*nr,nc=2ull*nq,ny=9ull*n,extra=0;
#else
    size_t rows=7ull*n+3ull*nr+5,nx=4*L*rows,na=np+1,nb=0,nc=0,ny=9ull*nr;
    size_t extra=np*sizeof(Ring<T>);
#endif
    double *d=nullptr;
    auto err=cudaMalloc(&d,(nx+na+nb+nc+4*ny*L)*sizeof(double)+extra);
    if(err)return int(err);
    double *a=d+nx,*b=a+na,*c=b+nb,*u=c+nc;
    gs::Output out{u,u+ny*L,u+2*ny*L,u+3*ny*L,static_cast<long long>(ny),L};
    err=cudaMemcpy(d,x,nx*sizeof(double),cudaMemcpyHostToDevice);
    if(!err)err=cudaMemcpy(a,p,na*sizeof(double),cudaMemcpyHostToDevice);
#ifdef AXIAL_GREEN
    if(!err)err=cudaMemcpy(b,r,nb*sizeof(double),cudaMemcpyHostToDevice);
    if(!err)err=cudaMemcpy(c,q,nc*sizeof(double),cudaMemcpyHostToDevice);
    if(!err)contour<T><<<n,lanes>>>(d,a,b,nr,c,nq,n,out);
#else
    gs::Input in{d,d+rows*L,d+2*rows*L,d+3*rows*L,static_cast<long long>(rows),L};
    auto rings=reinterpret_cast<Ring<T>*>(u+4*ny*L);
    if(!err)coefficients<T><<<(np+63)/64,64>>>(in,a,n,np,rings);
    if(!err)err=cudaGetLastError();
    if(!err)radiation<T><<<nr,lanes>>>(in,n,nr,rings,np,nq!=0,out);
#endif
    if(!err)err=cudaGetLastError();
    for(int h=0;h<4&&!err;++h)
        err=cudaMemcpy(dst[h],u+h*ny*L,ny*L*sizeof(double),cudaMemcpyDeviceToHost);
    cudaFree(d);
    return int(err);
}
}
#ifdef AXIAL_GREEN
#define AXIAL_EXT green_project_extended
#else
#define AXIAL_EXT bessel_project_extended
#endif
extern "C" __declspec(dllexport) int AXIAL_EXT(const double* x,int n,const double* p,int np,
        const double* r,int nr,const double* q,int nq,int L,double** dst){
    using namespace extended;
    if(L==1)return project<double>(x,n,p,np,r,nr,q,nq,L,dst);
    if(L==2)return project<gs::Expansion<2>>(x,n,p,np,r,nr,q,nq,L,dst);
    if(L==4)return project<gs::Expansion<4>>(x,n,p,np,r,nr,q,nq,L,dst);
    return -1;
}
