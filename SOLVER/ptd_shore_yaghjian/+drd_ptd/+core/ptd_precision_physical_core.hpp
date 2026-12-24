#pragma once
#ifndef PTD_DEVICE
#define PTD_DEVICE
#endif
namespace ptd {
template<class R> struct C {R r,i;};
template<class R> PTD_DEVICE C<R> add(C<R>a,C<R>b){return {a.r+b.r,a.i+b.i};}
template<class R> PTD_DEVICE C<R> sub(C<R>a,C<R>b){return {a.r-b.r,a.i-b.i};}
template<class R> PTD_DEVICE C<R> mul(C<R>a,C<R>b){return {a.r*b.r-a.i*b.i,a.r*b.i+a.i*b.r};}
template<class R> PTD_DEVICE C<R> scale(C<R>a,R b){return {a.r*b,a.i*b};}
template<class R> PTD_DEVICE C<R> conj(C<R>a){return {a.r,-a.i};}
template<class R> PTD_DEVICE C<R> div(C<R>a,C<R>b){
    R d=b.r*b.r+b.i*b.i;return {(a.r*b.r+a.i*b.i)/d,(a.i*b.r-a.r*b.i)/d};
}
template<class R> PTD_DEVICE C<R> cis(R a){return {cos(a),sin(a)};}
template<class R> PTD_DEVICE R abs(R a){return a<R(0)?-a:a;}
template<class R> PTD_DEVICE R clamp(R a){return a<R(-1)?R(-1):(a>R(1)?R(1):a);}
template<class R> PTD_DEVICE R dot(const R*a,const R*b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
template<class R> PTD_DEVICE bool normalize(R*a){
    R d=sqrt(dot(a,a));if(d==R(0))return false;
    for(int j=0;j<3;++j)a[j]=a[j]/d;return true;
}
template<class R> PTD_DEVICE C<R> regular(C<R>a,R floor){
    R m=sqrt(a.r*a.r+a.i*a.i);
    if(m>=floor)return a;
    if(m==R(0))return {floor,R(0)};
    return scale(a,floor/m);
}
template<class R> struct Prepared {
    R point[3],x[3],y[3],z[3],spectral[3],ct0,st0,cph,cot;
    C<R> tm,te;
};
template<class R> struct Input {
    const double* data;long long rows,ns,nt;int limbs;const double* flags;
    PTD_DEVICE R real(long long row)const{return Transport<R>::load(data,rows,row,limbs,false);}
    PTD_DEVICE C<R> complex(long long row)const{return {real(row),Transport<R>::load(data,rows,row,limbs,true)};}
    PTD_DEVICE R parameter(int j)const{return real(22*ns+3*nt+j);}
};

// Target-independent Shore-Yaghjian preparation in the selected arithmetic.
// Half-angle identities equal acos/atan2 preparation on the public branches,
// but avoid rounding angles and avoid cancellation near either face.
template<class R> PTD_DEVICE bool prepare(const Input<R>&in,long long si,Prepared<R>&s){
    const double*f=in.flags;R d[3];
    for(int c=0;c<3;++c){
        s.point[c]=in.real(si+in.ns*c);
        s.x[c]=in.real(si+in.ns*(3+c));s.y[c]=in.real(si+in.ns*(6+c));
        s.z[c]=in.real(si+in.ns*(9+c));d[c]=in.real(si+in.ns*(12+c));
    }
    if(!normalize(s.x)||!normalize(s.y)||!normalize(s.z)||!normalize(d))return false;
    for(int c=0;c<3;++c){
        s.x[c]=s.x[c]*R(f[5]);s.y[c]=s.y[c]*R(f[6]);s.z[c]=s.z[c]*R(f[5]*f[6]);
        if(f[7])d[c]=-d[c];
    }
    s.ct0=clamp(dot(d,s.z));s.st0=sqrt(R(1)-s.ct0*s.ct0);
    R minimum=in.parameter(4);if(s.st0<minimum)s.st0=minimum;
    R lx=dot(d,s.x),ly=dot(d,s.y),rho=sqrt(lx*lx+ly*ly),sh;
    if(rho==R(0)){sh=R(0);s.cph=R(1);}
    else if(lx>=R(0)){
        s.cph=sqrt((rho+lx)/(R(2)*rho));sh=abs(ly)/(R(2)*rho*s.cph);
    }else{
        sh=sqrt((rho-lx)/(R(2)*rho));s.cph=abs(ly)/(R(2)*rho*sh);
    }
    R side=ly<R(0)?R(-1):R(1);
    C<R> ez{R(0),R(0)},hz{R(0),R(0)};
    for(int c=0;c<3;++c){
        ez=add(ez,scale(conj(in.complex(si+in.ns*(15+c))),s.z[c]));
        hz=add(hz,scale(conj(in.complex(si+in.ns*(18+c))),s.z[c]));
        s.spectral[c]=s.st0*s.x[c]-s.ct0*s.z[c];
    }
    if(f[8]){ez=scale(conj(ez),R(-1));hz=scale(conj(hz),R(-1));}
    R weight=in.parameter(5)*in.parameter(6)*in.real(si+21*in.ns)*R(f[5]*f[6]);
    s.cot=s.ct0/s.st0;
    s.tm=scale(ez,weight*R(f[9])*R(2)*sh/(s.st0*s.st0));
    s.te=scale(hz,-weight*R(f[10])*side/s.st0);
    return true;
}

// Source-target radiation formulas shared by native and CUDA. These are the
// existing PTD QD/CUDA formulas with precise prepared values and raw targets.
template<class R> PTD_DEVICE int evaluate(const Input<R>&in,const Prepared<R>*sources,
    long long ti,double* ec,double* hc,int output_limbs){
    R target[3];for(int c=0;c<3;++c)target[c]=in.real(22*in.ns+ti+in.nt*c);
    const double*f=in.flags;bool far_mode=f[0]!=0;
    if(far_mode&&!normalize(target))return 1;
    R k=in.parameter(0),eta=in.parameter(1),radius=in.parameter(2),floor=in.parameter(3);
    if(!(eta>R(0))||!(radius>R(0))||!(floor>R(0))||!(in.parameter(4)>R(0)))return 2;
    R inv4pi=R(1)/(R(4)*Transport<R>::pi()),inveta=R(1)/eta;
    C<R> e[3]={{R(0),R(0)},{R(0),R(0)},{R(0),R(0)}};
    C<R> h[3]={{R(0),R(0)},{R(0),R(0)},{R(0),R(0)}};
    if(far_mode&&!Transport<R>::phase_ok(k*radius))return 4;
    for(long long si=0;si<in.ns;++si){
        const Prepared<R>&s=sources[si];R d[3];C<R> common;
        if(!far_mode){
            for(int c=0;c<3;++c)d[c]=target[c]-s.point[c];
            R dist=sqrt(dot(d,d));if(dist==R(0))return 3;
            for(int c=0;c<3;++c)d[c]=d[c]/dist;
            if(!Transport<R>::phase_ok(k*dist))return 4;
            common=scale(cis(-k*dist),inv4pi/dist);
        }else{
            for(int c=0;c<3;++c)d[c]=target[c];
            R phase=R(f[2])*k*dot(d,s.point);
            if(!Transport<R>::phase_ok(phase))return 4;
            common=scale(mul(cis(-k*radius),cis(phase)),inv4pi/radius);
        }
        R lx=dot(d,s.x),ly=dot(d,s.y),ct=clamp(dot(d,s.z)),st=sqrt(lx*lx+ly*ly),cp(1),sp(0);
        if(st!=R(0)){cp=lx/st;sp=ly/st;}
        R th[3],ph[3];
        for(int c=0;c<3;++c){th[c]=ct*cp*s.x[c]+ct*sp*s.y[c]-st*s.z[c];ph[c]=-sp*s.x[c]+cp*s.y[c];}
        R mu=(clamp(dot(d,s.spectral))-s.ct0*s.ct0)/(s.st0*s.st0),arg=(R(1)-mu)/R(2);
        C<R> sa=arg>=R(0)?C<R>{sqrt(arg),R(0)}:C<R>{R(0),(f[1]?R(-1):R(1))*sqrt(-arg)};
        sa=regular(sa,floor);C<R> shared=regular(add(C<R>{s.cph,R(0)},sa),floor);
        C<R> tms=mul(common,mul(div(C<R>{st,R(0)},shared),s.tm));
        C<R> theta_term=add(C<R>{cp*ct,R(0)},scale(add(C<R>{R(1),R(0)},scale(sa,R(2)*s.cph)),st*s.cot));
        C<R> tes=mul(common,mul(div(C<R>{R(1),R(0)},regular(mul(sa,shared),floor)),scale(s.te,eta)));
        C<R> inc[3];
        for(int c=0;c<3;++c){
            C<R> tev=sub(C<R>{R(f[3])*sp*ph[c],R(0)},scale(theta_term,R(f[4])*th[c]));
            inc[c]=add(scale(tms,th[c]),mul(tes,tev));e[c]=add(e[c],inc[c]);
        }
        h[0]=add(h[0],scale(sub(scale(inc[2],d[1]),scale(inc[1],d[2])),inveta));
        h[1]=add(h[1],scale(sub(scale(inc[0],d[2]),scale(inc[2],d[0])),inveta));
        h[2]=add(h[2],scale(sub(scale(inc[1],d[0]),scale(inc[0],d[1])),inveta));
    }
    for(int c=0;c<3;++c){
        long long row=ti+in.nt*c,rows=3*in.nt;
        Transport<R>::store(e[c].r,ec,rows,row,output_limbs,false);
        Transport<R>::store(e[c].i,ec,rows,row,output_limbs,true);
        Transport<R>::store(h[c].r,hc,rows,row,output_limbs,false);
        Transport<R>::store(h[c].i,hc,rows,row,output_limbs,true);
    }
    return 0;
}
} // namespace ptd
