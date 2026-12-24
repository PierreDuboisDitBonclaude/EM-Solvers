// Reuse established precision arithmetic without changing the existing library.
#include "swe_field_cuda_precision_backend.cu"
#include "swe_field_sparse_precision_wire.hpp"
#include <algorithm>
#include <chrono>
#include <vector>

namespace {
template<int L> __device__ C<L> sparse_q(std::size_t index, std::size_t count,
    const double *qr,const long long *qre,const double *qi,const long long *qie) {
  C<L> value=czero<L>();
  for(int l=0;l<L;++l) {
    const std::size_t slot=index+count*l;
    S<L> r=sfromx(xfrom<L>(qr[slot])),i=sfromx(xfrom<L>(qi[slot]));
    r.e+=qre[slot]; i.e+=qie[slot];
    value.r=sadd(value.r,r); value.i=sadd(value.i,i);
  }
  return value;
}

template<int L> __global__ void sparse_factors(int N,int groups,const int *abs_m,
    X<L> *a,X<L> *b,X<L> *alpha) {
  const std::size_t slot=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(slot>=std::size_t(N)*groups) return;
  const int n=int(slot%N)+1,m=abs_m[slot/N];
  if(n<=m+1) { a[slot]=xzero<L>(); b[slot]=xzero<L>(); }
  else {
    X<L> nn=xfrom<L>(n),mm=xfrom<L>(m),nm1=xfrom<L>(n-1);
    X<L> nn2=xmul(nn,nn),mm2=xmul(mm,mm);
    a[slot]=xsqrt(xdiv(xsub(xscale(nn2,4),xfrom<L>(1)),xsub(nn2,mm2)));
    b[slot]=xsqrt(xdiv(xmul(xfrom<L>(2*n+1),xsub(xmul(nm1,nm1),mm2)),
        xmul(xfrom<L>(2*n-3),xsub(nn2,mm2))));
  }
  // Multiply in the selected arithmetic, not signed 32-bit integer arithmetic.
  if(slot<std::size_t(N)) alpha[n-1]=xdiv(xfrom<L>(1),xsqrt(xmul(
      xscale(xpi<L>(),2),xmul(xfrom<L>(n),xfrom<L>(n+1)))));
}

template<int L> __device__ void sparse_add(C<L> total[6],int N,int K,int row,int n,int m,
    const S<L>& p,const S<L>& d,const S<L>& v,const X<L>& argument,
    const C<L>& phase,const X<L>& far_scale,const S<L>* j,const S<L>* y,bool far,
    X<L> alpha,const double* qr,const long long* qre,const double* qi,const long long* qie) {
  const std::size_t count=std::size_t(2)*K*N,index=2*(std::size_t(row)+std::size_t(K)*(n-1));
  const C<L> q1=sparse_q<L>(index,count,qr,qre,qi,qie),q2=sparse_q<L>(index+1,count,qr,qre,qi,qie);
  if(m>0&&(m&1)) alpha=xneg(alpha);
  const C<L> pp=cmuls(phase,p),dp=cmuls(phase,d);
  const C<L> vp=cmul(cmuls(phase,v),cfromxy(xzero<L>(),xfrom<L>(m)));
  C<L> r1,r2; radial_pair(n,far,far_scale,j,y,r1,r2);
  if(!far) {
    const X<L> beta=xdiv(xmul(xfrom<L>(n),xfrom<L>(n+1)),argument);
    total[0]=cadd(total[0],cmulx(cmul(cmul(r1,pp),q2),xmul(alpha,beta)));
    total[3]=cadd(total[3],cmulx(cmul(cmul(r1,pp),q1),xmul(alpha,beta)));
  }
  total[1]=cadd(total[1],cmulx(cadd(cmul(cmul(r1,vp),q1),cmul(cmul(r2,dp),q2)),alpha));
  total[2]=cadd(total[2],cmulx(cadd(cneg(cmul(cmul(r1,dp),q1)),cmul(cmul(r2,vp),q2)),alpha));
  total[4]=cadd(total[4],cmulx(cadd(cmul(cmul(r1,vp),q2),cmul(cmul(r2,dp),q1)),alpha));
  total[5]=cadd(total[5],cmulx(cadd(cneg(cmul(cmul(r1,dp),q2)),cmul(cmul(r2,vp),q1)),alpha));
}

template<int L> __global__ void sparse_synthesis(SweSparsePrecisionJob job,int groups,
    const int* abs_m,const int* positive,const int* negative,
    const X<L>* a,const X<L>* b,const X<L>* alpha,const S<L>* jv,const S<L>* yv) {
  const long long point=static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;
  if(point>=job.points) return;
  S<L> k,eta,r; physics_values<L>(job.geometry,point,job.points,k,eta);
  X<L> st,ct,sp,cp;
  xsincos(xfrom<L>(job.theta[point]),st,ct);xsincos(xfrom<L>(job.phi[point]),sp,cp);
  geometry_values<L>(job.geometry,point,job.points,r,st,ct,sp,cp);
  const X<L> argument=job.farfield?xfrom<L>(1):real_argument(smul(k,r));
  const X<L> far_scale=xsqrt(xscale(xpi<L>(),4));
  const S<L>* j=job.farfield?nullptr:jv+point*(job.N+2);
  const S<L>* y=job.farfield?nullptr:yv+point*(job.N+2);
  C<L> total[6]; for(int c=0;c<6;++c) total[c]=czero<L>();
  S<L> diagonal_p=sfromx(xdiv(xfrom<L>(1),xsqrt(xfrom<L>(2)))),diagonal_d=szero<L>();
  int previous_m=0;
  for(int g=0;g<groups;++g) {
    const int m=abs_m[g];
    while(previous_m<m) {
      const int next=++previous_m;
      const X<L> f=xsqrt(xdiv(xfrom<L>(2*next+1),xfrom<L>(2*next)));
      const S<L> dp=smulx(diagonal_p,xmul(f,st));
      diagonal_d=smulx(sadd(smulx(diagonal_p,ct),smulx(diagonal_d,st)),f);
      diagonal_p=dp;
    }
    C<L> phases[2];
    for(int sign=0;sign<2;++sign) {
      phases[sign]=cfromxy(xfrom<L>(1),xzero<L>());
      C<L> base=cfromxy(cp,sign?xneg(sp):sp); int power=m;
      while(power) { if(power&1) phases[sign]=cmul(phases[sign],base); base=cmul(base,base); power>>=1; }
    }
    auto process=[&](int n,const S<L>& p,const S<L>& d) {
      S<L> v=szero<L>();
      if(fabs(xvisible(st))>1e-12) v=sdivx(p,st);
      else if(m==1) v=xvisible(ct)>=0?d:sneg(d);
      const int rows[2]={positive[g],negative[g]};
      for(int sign=0;sign<2;++sign) if(rows[sign]>=0)
        sparse_add(total,job.N,job.modes,rows[sign],n,sign?-m:m,p,d,v,argument,
            phases[sign],far_scale,j,y,job.farfield!=0,alpha[n-1],job.qr,job.qre,job.qi,job.qie);
    };
    S<L> pp=diagonal_p,pd=diagonal_d;
    if(m>=1) process(m,pp,pd);
    if(m<job.N) {
      const X<L> f=xsqrt(xfrom<L>(2*m+3));
      S<L> p=smulx(pp,xmul(f,ct)),d=smulx(sadd(smulx(pp,xneg(st)),smulx(pd,ct)),f);
      process(m+1,p,d);
      for(int n=m+2;n<=job.N;++n) {
        const std::size_t s=std::size_t(g)*job.N+n-1;
        const S<L> np=ssub(smulx(p,xmul(a[s],ct)),smulx(pp,b[s]));
        const S<L> nd=ssub(smulx(sadd(smulx(p,xneg(st)),smulx(d,ct)),a[s]),smulx(pd,b[s]));
        pp=p;pd=d;p=np;d=nd;process(n,p,d);
      }
    }
  }
  const S<L> root_eta=scaled_sqrt(eta),es=sdiv(k,root_eta);
  const C<L> hs={szero<L>(),sneg(smul(k,root_eta))};
  for(int c=0;c<3;++c) { total[c]=cmuls(total[c],es);total[c+3]=cmul(total[c+3],hs); }
  for(int family=0;family<2;++family) {
    const C<L>* t=total+3*family;
    C<L> xyz[3];
    xyz[0]=cadd(cadd(cmulx(t[0],xmul(st,cp)),cmulx(t[1],xmul(ct,cp))),cmulx(t[2],xneg(sp)));
    xyz[1]=cadd(cadd(cmulx(t[0],xmul(st,sp)),cmulx(t[1],xmul(ct,sp))),cmulx(t[2],cp));
    xyz[2]=cadd(cmulx(t[0],ct),cmulx(t[1],xneg(st)));
    for(int c=0;c<3;++c) store_value(xyz[c],point,c,job.points,
        family?job.hr:job.er,family?job.hi:job.ei,family?job.hrc:job.erc,family?job.hic:job.eic,
        family?job.hre:job.ere,family?job.hie:job.eie);
  }
}

template<class T> bool sparse_download(T* host,const T* device,std::size_t columns,
    std::size_t total,std::size_t offset,std::size_t batch) {
  return cudaMemcpy2D(host+offset,total*sizeof(T),device,batch*sizeof(T),
      batch*sizeof(T),columns,cudaMemcpyDeviceToHost)==cudaSuccess;
}

template<int L> int sparse_run(SweSparsePrecisionJob& job,char* error,int capacity) {
  const auto start=std::chrono::steady_clock::now();
  std::vector<int> am,positive,negative;
  for(int row=0;row<job.modes;++row) am.push_back(std::abs(job.m[row]));
  std::sort(am.begin(),am.end()); am.erase(std::unique(am.begin(),am.end()),am.end());
  positive.assign(am.size(),-1); negative.assign(am.size(),-1);
  for(int row=0;row<job.modes;++row) {
    auto g=std::lower_bound(am.begin(),am.end(),std::abs(job.m[row]))-am.begin();
    (job.m[row]<0?negative:positive)[g]=row;
  }
  const std::size_t qcount=std::size_t(2)*job.modes*job.N*L;
  DeviceBuffer<double> qr,qi,geo,theta,phi,er,ei,hr,hi,erc,eic,hrc,hic;
  DeviceBuffer<long long> qre,qie,ere,eie,hre,hie;
  DeviceBuffer<int> gm,gp,gn;
  DeviceBuffer<X<L>> a,b,alpha;
  DeviceBuffer<S<L>> j,y;
  if(!copy_input(qr,job.qr,qcount)||!copy_input(qi,job.qi,qcount)||
     !copy_input(qre,job.qre,qcount)||!copy_input(qie,job.qie,qcount)||
     !copy_input(gm,am.data(),am.size())||!copy_input(gp,positive.data(),am.size())||
     !copy_input(gn,negative.data(),am.size())||!a.allocate(std::size_t(job.N)*am.size())||
     !b.allocate(std::size_t(job.N)*am.size())||!alpha.allocate(job.N)) {
    set_error(error,capacity,"Sparse CUDA coefficient allocation/copy failed.");return 1;
  }
  sparse_factors<L><<<int((std::size_t(job.N)*am.size()+127)/128),128>>>(
      job.N,int(am.size()),gm.data,a.data,b.data,alpha.data);
  std::size_t free_bytes=0,total_bytes=0;
  if(cudaMemGetInfo(&free_bytes,&total_bytes)!=cudaSuccess) return 2;
  const std::size_t per_point=40*(1+2*L)*sizeof(double)+
      (12+12*L)*sizeof(double)+12*sizeof(long long)+(job.farfield?0:2*std::size_t(job.N+2)*sizeof(S<L>));
  const std::size_t batch=std::min(std::size_t(job.points),std::min(std::size_t(job.batch_points),
      std::size_t(double(free_bytes)*0.65)/per_point));
  if(batch==0) { set_error(error,capacity,"Insufficient CUDA memory for one sparse target point.");return 3; }
  if(!geo.allocate(batch*40*(1+2*L))||!theta.allocate(batch)||!phi.allocate(batch)||!er.allocate(batch*3)||!ei.allocate(batch*3)||
     !hr.allocate(batch*3)||!hi.allocate(batch*3)||!erc.allocate(batch*3*L)||!eic.allocate(batch*3*L)||
     !hrc.allocate(batch*3*L)||!hic.allocate(batch*3*L)||!ere.allocate(batch*3)||!eie.allocate(batch*3)||
     !hre.allocate(batch*3)||!hie.allocate(batch*3)||
     (!job.farfield&&(!j.allocate(batch*(job.N+2))||!y.allocate(batch*(job.N+2))))) {
    set_error(error,capacity,"Sparse CUDA target workspace allocation failed.");return 4;
  }
  for(std::size_t offset=0;offset<std::size_t(job.points);offset+=batch) {
    const std::size_t count=std::min(batch,std::size_t(job.points)-offset);
    if(cudaMemcpy2D(geo.data,count*sizeof(double),job.geometry+offset,job.points*sizeof(double),
        count*sizeof(double),40*(1+2*L),cudaMemcpyHostToDevice)!=cudaSuccess ||
       cudaMemcpy(theta.data,job.theta+offset,count*sizeof(double),cudaMemcpyHostToDevice)!=cudaSuccess ||
       cudaMemcpy(phi.data,job.phi+offset,count*sizeof(double),cudaMemcpyHostToDevice)!=cudaSuccess) return 5;
    SweSparsePrecisionJob d=job;
    d.points=count;d.geometry=geo.data;d.theta=theta.data;d.phi=phi.data;d.qr=qr.data;d.qi=qi.data;d.qre=qre.data;d.qie=qie.data;
    d.er=er.data;d.ei=ei.data;d.hr=hr.data;d.hi=hi.data;d.erc=erc.data;d.eic=eic.data;
    d.hrc=hrc.data;d.hic=hic.data;d.ere=ere.data;d.eie=eie.data;d.hre=hre.data;d.hie=hie.data;
    if(!job.farfield) radial_kernel<L><<<int((count+63)/64),64>>>(job.N,count,geo.data,1,j.data,y.data);
    sparse_synthesis<L><<<int((count+63)/64),64>>>(d,int(am.size()),gm.data,gp.data,gn.data,
        a.data,b.data,alpha.data,j.data,y.data);
    cudaError_t status=cudaGetLastError(); if(status==cudaSuccess) status=cudaDeviceSynchronize();
    if(status!=cudaSuccess) { set_error(error,capacity,cudaGetErrorString(status));return 6; }
#define SPARSE_OUT(name,cols) if(!sparse_download(job.name,name.data,cols,job.points,offset,count)) return 7;
    SPARSE_OUT(er,3) SPARSE_OUT(ei,3) SPARSE_OUT(hr,3) SPARSE_OUT(hi,3)
    SPARSE_OUT(erc,3*L) SPARSE_OUT(eic,3*L) SPARSE_OUT(hrc,3*L) SPARSE_OUT(hic,3*L)
    SPARSE_OUT(ere,3) SPARSE_OUT(eie,3) SPARSE_OUT(hre,3) SPARSE_OUT(hie,3)
#undef SPARSE_OUT
  }
  job.batch_points=batch;
  job.seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
  return 0;
}
}

DRD_EXPORT int swe_field_sparse_precision_v1(SweSparsePrecisionJob* job,char* error,int capacity) {
  if(!job||job->N<1||job->modes<1||job->points<1||job->batch_points<1) return 8;
  if(job->limbs==1) return sparse_run<1>(*job,error,capacity);
  if(job->limbs==2) return sparse_run<2>(*job,error,capacity);
  if(job->limbs==4) return sparse_run<4>(*job,error,capacity);
  set_error(error,capacity,"Unsupported sparse CUDA precision.");return 9;
}
