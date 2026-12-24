// Sampling metadata: angle units, generated-grid flags, quadrature, polarization.
// Supplied nodes are promoted; only implicit GL nodes undergo root refinement.
template <int L>
__device__ void legendre_core(const X<L> &z, int N, X<L> &pn, X<L> &derivative) {
  X<L> previous = xfrom<L>(1.0); pn = z;
  for (int n=2; n<=N; ++n) {
    const X<L> next = xdiv(xsub(xscale(xmul(z,pn),double(2*n-1)),
        xscale(previous,double(n-1))),xfrom<L>(double(n)));
    previous = pn; pn = next;
  }
  derivative = xdiv(xscale(xsub(xmul(z,pn),previous),double(N)),
      xsub(xmul(z,z),xfrom<L>(1.0)));
}

template <int L>
__global__ void azimuth_kernel(int ts, int ps, const double *phi,
    const double *meta,const double *boundary,int *invalid,X<L> *sampling) {
  const int p=blockIdx.x*blockDim.x+threadIdx.x;
  if(p>=ps) return;
  X<L> angle=sunscale(boundary_value<L>(boundary,16+ts+p,16+ts+ps),invalid);
  if(meta[1]==1) angle=xdiv(xmul(angle,xpi<L>()),xfrom<L>(180.0));
  else if(meta[1]==2) angle=xdiv(xscale(xpi<L>(),double(2*p)),xfrom<L>(double(ps)));
  xsincos(angle,sampling[3*ts+ps+p],sampling[3*ts+p]);
}

template <int L>
__device__ void cut_basis_core(C<L> &et,C<L> &ep,double signed_code,double phi) {
  const int code=static_cast<int>(signed_code);
  if(abs(code)==1) return;
  C<L> ex=et,ey=ep;
  if(abs(code)==2) {
    const X<L> inv=xdiv(xfrom<L>(1.0),xsqrt(xfrom<L>(2.0)));
    ex=cmulx(cadd(et,ep),inv);
    ey=cmul(cmulx(cadd(et,cneg(ep)),inv),
        cfromxy(xzero<L>(),xfrom<L>(code>0?-1.0:1.0)));
  }
  X<L> sn,cs;
  xsincos(xdiv(xscale(xpi<L>(),phi),xfrom<L>(180.0)),sn,cs);
  et=cadd(cmulx(ex,cs),cmulx(ey,sn));
  ep=cadd(cmulx(ex,xneg(sn)),cmulx(ey,cs));
}

template <int L>
__global__ void sampling_core(int ts,int ps,const double *theta,
    const double *weights,const double *meta,
    const double *er,const double *ei,const double *tr,const double *ti,
    const double *pr,const double *pi,const double *boundary,int *invalid,X<L> *sampling,C<L> *field) {
  const int t=blockIdx.x*blockDim.x+threadIdx.x;
  if(t>=ts) return;
  const size_t count=static_cast<size_t>(ts)*ps;
  const X<L> one=xfrom<L>(1.0);
  const int rows=16+ts+ps;
  X<L> angle=sunscale(boundary_value<L>(boundary,16+t,rows),invalid),st,ct;
  if(meta[0]==3) {
    angle=xadd(sunscale(boundary_value<L>(boundary,10,rows),invalid),
        xmul(angle,sunscale(boundary_value<L>(boundary,11,rows),invalid)));
  }
  if(meta[0]==1 || meta[0]==3) angle=xdiv(xmul(angle,xpi<L>()),xfrom<L>(180.0));
  xsincos(angle,st,ct);
  if(meta[0]==2) {
    for(int iteration=0;iteration<20;++iteration) {
      X<L> pn,derivative;legendre_core(ct,ts,pn,derivative);
      const X<L> next=xsub(ct,xdiv(pn,derivative));
      bool same=true;for(int l=0;l<L;++l) same= same && next.v[l]==ct.v[l];
      if(same) break;
      ct=next;
    }
    st=xsqrt(xsub(one,xmul(ct,ct)));
  } else if(siszero(sfromx(angle))) {
    st=xzero<L>();ct=one;
  } else if(siszero(sfromx(xsub(angle,xpi<L>())))) {
    st=xzero<L>();ct=xneg(one);
  }
  sampling[t]=st; sampling[ts+t]=ct;
  X<L> weight=xfrom<L>(weights[t]);
  if(meta[2]==1) {
    X<L> pn,derivative;legendre_core(ct,ts,pn,derivative);
    weight=xdiv(xfrom<L>(2.0),xmul(xsub(one,xmul(ct,ct)),xmul(derivative,derivative)));
  } else if(meta[2]==2) {
    const int K=ts-1;
    if(t==0 || t==K) weight=xdiv(one,xfrom<L>(double(K*K-(K%2==0?1:0))));
    else {
      const X<L> a=xdiv(xscale(xpi<L>(),double(t)),xfrom<L>(double(K)));
      X<L> v=one,sn,cs;
      for(int j=1;j<=(K-1)/2;++j) {
        xsincos(xscale(a,double(2*j)),sn,cs);
        v=xsub(v,xdiv(xscale(cs,2.0),xfrom<L>(double(4*j*j-1))));
      }
      if(K%2==0) {
        xsincos(xscale(a,double(K)),sn,cs);
        v=xsub(v,xdiv(cs,xfrom<L>(double(K*K-1))));
      }
      weight=xdiv(xscale(v,2.0),xfrom<L>(double(K)));
    }
  }
  sampling[2*ts+t]=weight;
  C<L> et0=field_sample<L>(tr,ti,ps*t,count);
  C<L> ep0=field_sample<L>(pr,pi,ps*t,count);
  if(meta[5]!=0) cut_basis_core(et0,ep0,er[ps*t+count*(2*L+1)],ei[ps*t+count*(2*L+1)]);
  X<L> s0,c0;
  xsincos(xdiv(xmul(xpi<L>(),sunscale(boundary_value<L>(boundary,12,rows),invalid)),xfrom<L>(180.0)),s0,c0);
  for(int p=0;p<ps;++p) {
    const size_t index=p+static_cast<size_t>(ps)*t;
    C<L> et=field_sample<L>(tr,ti,index,count),ep=field_sample<L>(pr,pi,index,count);
    if(meta[5]!=0) cut_basis_core(et,ep,er[index+count*(2*L+1)],ei[index+count*(2*L+1)]);
    if(meta[3]!=0) {
      const X<L> cp=sampling[3*ts+p],sp=sampling[3*ts+ps+p];
      const X<L> cd=xadd(xmul(cp,c0),xmul(sp,s0)),sd=xsub(xmul(sp,c0),xmul(cp,s0));
      if(meta[3]==1) {
        et=cadd(cmulx(et0,cd),cmulx(ep0,sd));
        ep=cadd(cmulx(et0,xneg(sd)),cmulx(ep0,cd));
      } else if(meta[3]==2 || meta[3]==3) {
        const C<L> phase=cfromxy(cd,meta[3]==2?xneg(sd):sd);
        et=cmul(et0,phase);ep=cmul(ep0,phase);
      } else {et=et0;ep=ep0;}
    }
    field[index]=field_sample<L>(er,ei,index,count);
    field[index+count]=et;field[index+2*count]=ep;
  }
  if(meta[3]!=0 && xvisible(st)==0.0) {
    C<L> vx=czero<L>(),vy=czero<L>();
    for(int p=0;p<ps;++p) {
      const size_t index=p+static_cast<size_t>(ps)*t;
      const X<L> cp=sampling[3*ts+p],sp=sampling[3*ts+ps+p];
      const C<L> et=field[index+count],ep=field[index+2*count];
      vx=cadd(vx,cadd(cmulx(et,xmul(ct,cp)),cmulx(ep,xneg(sp))));
      vy=cadd(vy,cadd(cmulx(et,xmul(ct,sp)),cmulx(ep,cp)));
    }
    const X<L> inv=xdiv(one,xfrom<L>(double(ps)));
    vx=cmulx(vx,inv);vy=cmulx(vy,inv);
    for(int p=0;p<ps;++p) {
      const size_t index=p+static_cast<size_t>(ps)*t;
      const X<L> cp=sampling[3*ts+p],sp=sampling[3*ts+ps+p];
      field[index+count]=cadd(cmulx(vx,xmul(ct,cp)),cmulx(vy,xmul(ct,sp)));
      field[index+2*count]=cadd(cmulx(vx,xneg(sp)),cmulx(vy,cp));
    }
  }
}

template <int L>
__device__ void spectrum_components(int m,int t,int ts,int ps,
    const X<L> *sampling,const C<L> *field,C<L> &cr,C<L> &ct,C<L> &cp) {
  cr=czero<L>();ct=czero<L>();cp=czero<L>();
  const size_t count=static_cast<size_t>(ts)*ps;
  for(int p=0;p<ps;++p) {
    const C<L> phase=cpow(cfromxy(sampling[3*ts+p],sampling[3*ts+ps+p]),m);
    const size_t index=p+static_cast<size_t>(ps)*t;
    cr=cadd(cr,cmul(phase,field[index]));
    ct=cadd(ct,cmul(phase,field[index+count]));
    cp=cadd(cp,cmul(phase,field[index+2*count]));
  }
  const X<L> factor=xmul(xdiv(xscale(xpi<L>(),2.0),xfrom<L>(double(ps))),sampling[2*ts+t]);
  cr=cmulx(cr,factor);ct=cmulx(ct,factor);cp=cmulx(cp,factor);
}
