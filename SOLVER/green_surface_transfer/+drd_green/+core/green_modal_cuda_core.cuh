#pragma once
#include "../+backends/+cuda/green_modal_cuda_api.hpp"
#include <vector>
#include <stdexcept>

namespace {
template<int L> using MR = Expansion<L>;
template<int L> using MC = ExpansionComplex<L>;

template<int L> __device__ MR<L> modal_phi(MR<L> x, MR<L> y) {
  if(expansion_is_zero(x) && expansion_is_zero(y)) return expansion_zero<L>();
  const long long common=expansion_is_zero(x)?y.exponent:(expansion_is_zero(y)?x.exponent:
      (x.exponent>y.exponent?x.exponent:y.exponent));
  const double seed_y=y.exponent-common < -1074 ? 0 : ldexp(y.limb[0],static_cast<int>(y.exponent-common));
  const double seed_x=x.exponent-common < -1074 ? 0 : ldexp(x.limb[0],static_cast<int>(x.exponent-common));
  MR<L> angle=expansion_from_double<L>(atan2(seed_y,seed_x));
  // Newton refinement uses expansion residuals; the double angle is only a seed.
  for(int iteration=0;iteration<L+1;++iteration) {
    MR<L> s,c;
    expansion_sincos(angle,s,c);
    MR<L> residual=expansion_subtract(expansion_multiply(y,c),expansion_multiply(x,s));
    MR<L> derivative=expansion_add(expansion_multiply(x,c),expansion_multiply(y,s));
    angle=expansion_add(angle,expansion_divide(residual,derivative));
  }
  if(angle.limb[0]<0)
    angle=expansion_add(angle,expansion_scale(pi_expansion<L>(),2));
  return angle;
}

template<> __device__ MR<0> modal_phi<0>(MR<0> x,MR<0> y) {
  double phi=atan2(y.limb[0],x.limb[0]);
  if(phi<0) phi+=6.283185307179586476925286766559005768;
  return expansion_from_double<0>(phi);
}

template<int L> __device__ void modal_rotate(const MC<L> *in,const MR<L> *rotation,
                                             MC<L> *out,bool to_global) {
  for(int c=0;c<3;++c) {
    out[c]=complex_zero<L>();
    for(int k=0;k<3;++k)
      out[c]=complex_add(out[c],complex_scale(in[k],
          rotation[to_global ? c+3*k : k+3*c]));
  }
}
template<int L> __device__ void modal_cylindrical(const MC<L> *in,MR<L> phi,
                                                  MC<L> *out,bool to_cartesian) {
  MR<L> s,c;
  expansion_sincos(phi,s,c);
  out[0]=to_cartesian
      ? complex_subtract(complex_scale(in[0],c),complex_scale(in[1],s))
      : complex_add(complex_scale(in[0],c),complex_scale(in[1],s));
  out[1]=to_cartesian
      ? complex_add(complex_scale(in[0],s),complex_scale(in[1],c))
      : complex_subtract(complex_scale(in[1],c),complex_scale(in[0],s));
  out[2]=in[2];
}

template<int L> __global__ void modal_geometry(
    int n,const MR<L> *xyz,const MR<L> *origin,const MR<L> *rotation,
    MR<L> *global,MR<L> *local,MR<L> *phi) {
  const int p=blockIdx.x*blockDim.x+threadIdx.x;
  if(p>=n) return;
  MR<L> point[3];
  for(int c=0;c<3;++c) {
    global[p+n*c]=xyz[p+n*c];
    point[c]=expansion_zero<L>();
    for(int g=0;g<3;++g)
      point[c]=expansion_add(point[c],expansion_multiply(
          expansion_subtract(xyz[p+n*g],
                             origin[g]),rotation[g+3*c]));
    local[p+n*c]=point[c];
  }
  phi[p]=modal_phi(point[0],point[1]);
}

template<int L> __global__ void modal_ring_geometry(
    int n,int nr,const int *ring,const MR<L> *local,const MR<L> *phi,
    const MR<L> *weight,MR<L> *rho,MR<L> *z,MR<L> *area,int *first) {
  const int r=blockIdx.x*blockDim.x+threadIdx.x;
  if(r>=nr) return;
  MR<L> rr=expansion_zero<L>(),zz=rr,ww=rr;
  int count=0,first_index=-1;
  for(int p=0;p<n;++p) if(ring[p]==r) {
    MR<L> x=local[p],y=local[p+n];
    rr=expansion_add(rr,expansion_sqrt(expansion_add(
        expansion_multiply(x,x),expansion_multiply(y,y))));
    zz=expansion_add(zz,local[p+2*n]);
    if(weight) ww=expansion_add(ww,weight[p]);
    if(first_index<0 || expansion_subtract(phi[p],phi[first_index]).limb[0]<0)
      first_index=p;
    ++count;
  }
  rho[r]=expansion_divide_double(rr,count);
  z[r]=expansion_divide_double(zz,count);
  area[r]=ww;
  first[r]=first_index;
}

template<int L> __global__ void modal_quadrature(
    int nk,int ns,int resample,const int *ring,const int *azimuth,const int *sizes,
    const MR<L> *source_xyz,const MR<L> *source_phi,const MR<L> *weight,
    const MR<L> *rho,const MR<L> *z,const MR<L> *area,
    const MR<L> *origin,const MR<L> *rotation,MR<L> *xyz,MR<L> *phi,MR<L> *w) {
  const int p=blockIdx.x*blockDim.x+threadIdx.x;
  if(p>=nk) return;
  if(!resample) {
    for(int c=0;c<3;++c) xyz[p+nk*c]=source_xyz[p+ns*c];
    phi[p]=source_phi[p];
    w[p]=weight[p];
    return;
  }
  const int r=ring[p];
  phi[p]=expansion_divide_double(
      expansion_scale(pi_expansion<L>(),2.0*azimuth[p]),sizes[r]);
  MR<L> s,c;
  expansion_sincos(phi[p],s,c);
  const MR<L> point[3]={expansion_multiply(rho[r],c),expansion_multiply(rho[r],s),z[r]};
  for(int g=0;g<3;++g) {
    MR<L> value=origin[g];
    for(int l=0;l<3;++l)
      value=expansion_add(value,expansion_multiply(point[l],rotation[g+3*l]));
    xyz[p+nk*g]=value;
  }
  w[p]=expansion_divide_double(area[r],sizes[r]);
}

template<int L> __device__ MR<L> modal_abs(MR<L> a) {
  return a.limb[0]<0 ? expansion_scale(a,-1) : a;
}

template<int L> __global__ void modal_validate_parameters(
    int ns,int nt,const MR<L>* weight,const MR<L>* normal,const MR<L>* rotation,
    const MR<L>* physics,int current,int electric,int direct,int* error) {
  const int p=blockIdx.x*blockDim.x+threadIdx.x;
  if(p<ns && !(weight[p].limb[0]>0)) atomicOr(error,1);
  if(p<nt && current && expansion_is_zero(normal[p]) &&
      expansion_is_zero(normal[p+nt]) && expansion_is_zero(normal[p+2*nt])) atomicOr(error,2);
  if(p!=0) return;
  if(electric && expansion_is_zero(physics[1])) atomicOr(error,4);
  if(direct) return;
  const MR<L> tolerance=expansion_from_double<L>(1e-10);
  for(int i=0;i<3;++i) for(int j=0;j<3;++j) {
    MR<L> dot=expansion_zero<L>();
    for(int c=0;c<3;++c) dot=expansion_add(dot,expansion_multiply(rotation[c+3*i],rotation[c+3*j]));
    const MR<L> residual=modal_abs(expansion_subtract(dot,expansion_from_double<L>(i==j?1:0)));
    if(expansion_subtract(residual,tolerance).limb[0]>0) atomicOr(error,8);
  }
  MR<L> determinant=expansion_zero<L>();
  for(int c=0;c<3;++c) {
    const int a=(c+1)%3,b=(c+2)%3;
    const MR<L> minor=expansion_subtract(expansion_multiply(rotation[1+3*a],rotation[2+3*b]),
                                        expansion_multiply(rotation[1+3*b],rotation[2+3*a]));
    determinant=expansion_add(determinant,expansion_multiply(rotation[3*c],minor));
  }
  if(!(determinant.limb[0]>0)) atomicOr(error,8);
}

template<int L> __global__ void modal_validate_rings(
    int n,const int* ring,const MR<L>* local,const MR<L>* phi,const MR<L>* weight,
    const MR<L>* rho,const MR<L>* z,const MR<L>* area,const int* first,
    double geometry_tolerance,int* error) {
  const int p=blockIdx.x*blockDim.x+threadIdx.x;
  if(p>=n) return;
  const int r=ring[p];
  MR<L> scale=expansion_from_double<L>(1);
  if(expansion_subtract(modal_abs(rho[r]),scale).limb[0]>0) scale=modal_abs(rho[r]);
  if(expansion_subtract(modal_abs(z[r]),scale).limb[0]>0) scale=modal_abs(z[r]);
  const MR<L> tolerance=expansion_scale(scale,geometry_tolerance);
  const MR<L> radial=expansion_sqrt(expansion_add(expansion_multiply(local[p],local[p]),
                                                expansion_multiply(local[p+n],local[p+n])));
  if(expansion_subtract(modal_abs(expansion_subtract(radial,rho[r])),tolerance).limb[0]>0 ||
      expansion_subtract(modal_abs(expansion_subtract(local[p+2*n],z[r])),tolerance).limb[0]>0)
    atomicOr(error,16);
  int count=0,rank=0;
  for(int q=0;q<n;++q) if(ring[q]==r) {
    ++count;
    const MR<L> delta=expansion_subtract(phi[q],phi[p]);
    if(delta.limb[0]<0 || (expansion_is_zero(delta) && q<p)) ++rank;
  }
  const MR<L> expected=expansion_add(phi[first[r]],expansion_divide_double(expansion_scale(pi_expansion<L>(),2.0*rank),count));
  if(expansion_subtract(modal_abs(expansion_subtract(phi[p],expected)),expansion_from_double<L>(1e-10)).limb[0]>0)
    atomicOr(error,32);
  if(weight) {
    if(!(weight[p].limb[0]>0)) atomicOr(error,1);
    MR<L> ws=modal_abs(weight[p]);
    if(expansion_subtract(ws,expansion_from_double<L>(1)).limb[0]<0) ws=expansion_from_double<L>(1);
    const MR<L> residual=modal_abs(expansion_subtract(weight[p],expansion_divide_double(area[r],count)));
    if(expansion_subtract(residual,expansion_scale(ws,1e-10)).limb[0]>0) atomicOr(error,32);
  }
}

template<int L> __device__ MR<L> modal_load_real(
    const drd_green_transport::Input& p,int i,int count,double fallback,bool imag=false) {
  const double* parts=imag?p.imag:p.real;
  const double* ex=imag?p.imag_exponent:p.real_exponent;
  const std::size_t es=imag?p.imag_exponent_stride:p.real_exponent_stride;
  if(!parts) return expansion_from_double<L>(fallback);
  MR<L> value=expansion_zero<L>();
  for(int l=p.limbs-1;l>=0;--l) {
    MR<L> term=expansion_from_double<L>(parts[i+count*l]);
    if(ex) term.exponent+=static_cast<long long>(ex[i+es*l]);
    value=expansion_add(value,term);
  }
  return value;
}
template<int L> __global__ void modal_decode(int n,drd_green_transport::Input p,
                                             const double* fallback,MR<L>* out) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n) out[i]=modal_load_real<L>(p,i,n,fallback?fallback[i]:0);
}
template<int L> __device__ MC<L> modal_load_current(int i,int ns,const double* jr,
    const double* ji,const drd_green_transport::Input& p) {
  return {modal_load_real<L>(p,i,ns*3,jr[i]),
          modal_load_real<L>(p,i,ns*3,ji?ji[i]:0,true)};
}
template<int L> __global__ void modal_direct_current(int ns,const double* jr,const double* ji,
    drd_green_transport::Input p,MC<L>* out) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<ns) for(int c=0;c<3;++c) out[i*3+c]=modal_load_current<L>(i+ns*c,ns,jr,ji,p);
}

template<int L> __global__ void modal_fourier(
    int ns,int nr,int nm,const int *ring,const int *modes,const MR<L> *phi,
    const MR<L> *rotation,const double *jr,const double *ji,drd_green_transport::Input input,MC<L> *coeff) {
  const int index=blockIdx.x*blockDim.x+threadIdx.x;
  if(index>=nr*nm) return;
  const int r=index%nr, mode=modes[index/nr];
  MC<L> sum[3]={complex_zero<L>(),complex_zero<L>(),complex_zero<L>()};
  int count=0;
  for(int p=0;p<ns;++p) if(ring[p]==r) {
    MC<L> global[3],local[3],cyl[3];
    for(int c=0;c<3;++c) global[c]=modal_load_current<L>(p+ns*c,ns,jr,ji,input);
    modal_rotate(global,rotation,local,false);
    modal_cylindrical(local,phi[p],cyl,false);
    MC<L> phase=complex_cis(expansion_scale(phi[p],-mode));
    for(int c=0;c<3;++c) sum[c]=complex_add(sum[c],complex_multiply(cyl[c],phase));
    ++count;
  }
  for(int c=0;c<3;++c)
    coeff[index*3+c]=complex_divide_real(sum[c],expansion_from_double<L>(count));
}

template<int L> __global__ void modal_selection(
    int nr,int nm,const int *modes,const MC<L> *coeff,const MR<L> *area,double tolerance,
    int automatic,int *selected) {
  if(blockIdx.x||threadIdx.x) return;
  MR<L> maximum=expansion_zero<L>();
  for(int m=0;m<nm;++m) {
    MR<L> energy=expansion_zero<L>();
    for(int r=0;r<nr;++r) for(int c=0;c<3;++c) {
      MC<L> v=coeff[(m*nr+r)*3+c];
      energy=expansion_add(energy,expansion_multiply(area[r],
          expansion_add(expansion_multiply(v.real,v.real),expansion_multiply(v.imag,v.imag))));
    }
    if(expansion_subtract(energy,maximum).limb[0]>0) maximum=energy;
  }
  for(int m=0;m<nm;++m) {
    MR<L> energy=expansion_zero<L>();
    for(int r=0;r<nr;++r) for(int c=0;c<3;++c) {
      MC<L> v=coeff[(m*nr+r)*3+c];
      energy=expansion_add(energy,expansion_multiply(area[r],
          expansion_add(expansion_multiply(v.real,v.real),expansion_multiply(v.imag,v.imag))));
    }
    selected[m]=!automatic || (expansion_is_zero(maximum) ? modes[m]==0 :
      expansion_subtract(energy,expansion_scale(maximum,tolerance)).limb[0]>=0);
  }
}

template<int L> __global__ void modal_synthesis(
    int nk,int nr,int nm,const int *ring,const int *modes,const int *selected,
    const MR<L> *phi,const MR<L> *rotation,const MC<L> *coeff,MC<L> *current) {
  const int index=blockIdx.x*blockDim.x+threadIdx.x;
  if(index>=nk*nm) return;
  const int p=index%nk,m=index/nk;
  if(!selected[m]) return;
  MC<L> cyl[3],local[3],global[3];
  MC<L> phase=complex_cis(expansion_scale(phi[p],modes[m]));
  for(int c=0;c<3;++c) cyl[c]=complex_multiply(coeff[(m*nr+ring[p])*3+c],phase);
  modal_cylindrical(cyl,phi[p],local,true);
  modal_rotate(local,rotation,global,true);
  for(int c=0;c<3;++c) current[(m*nk+p)*3+c]=global[c];
}

// Source-only diagnostics: same area-weighted energy as modal_selection.
template<int L> __global__ void modal_spectrum_energy(int nr,int nm,
    const MC<L>* coeff,const MR<L>* area,double* visible,double* imaginary,
    double* parts,double* iparts,double* exponents,double* iexponents) {
  const int m=blockIdx.x*blockDim.x+threadIdx.x;
  if(m>=nm) return;
  MR<L> energy=expansion_zero<L>();
  for(int r=0;r<nr;++r) for(int c=0;c<3;++c) {
    const MC<L> v=coeff[(m*nr+r)*3+c];
    energy=expansion_add(energy,expansion_multiply(area[r],
        expansion_add(expansion_multiply(v.real,v.real),expansion_multiply(v.imag,v.imag))));
  }
  store_expansion(MC<L>{energy,expansion_zero<L>()},m,nm*3,
      visible,imaginary,parts,iparts,exponents,iexponents);
}

template<int L> __global__ void modal_reconstruct(
    int nt,int nr,int nm,const int *ring,const int *modes,const int *selected,
    const MR<L> *phi,const MR<L> *rotation,const MR<L> *normal,
    const MC<L> *modal_e,const MC<L> *modal_h,int ce,int ch,int cj,
    double *er,double *ei,double *hr,double *hi,double *jr,double *ji,
    double *erc,double *eic,double *hrc,double *hic,double *jrc,double *jic,
    double *ere,double *eie,double *hre,double *hie,double *jre,double *jie,int direct) {
  const int p=blockIdx.x*blockDim.x+threadIdx.x;
  if(p>=nt) return;
  MC<L> ec[3]={complex_zero<L>(),complex_zero<L>(),complex_zero<L>()};
  MC<L> hc[3]={complex_zero<L>(),complex_zero<L>(),complex_zero<L>()};
  for(int m=0;m<nm;++m) if(selected[m]) {
    MC<L> phase=complex_cis(expansion_scale(phi[p],modes[m]));
    for(int c=0;c<3;++c) {
      ec[c]=complex_add(ec[c],complex_multiply(modal_e[(m*nr+ring[p])*3+c],phase));
      hc[c]=complex_add(hc[c],complex_multiply(modal_h[(m*nr+ring[p])*3+c],phase));
    }
  }
  MC<L> el[3],hl[3],e[3],h[3],j[3]={complex_zero<L>(),complex_zero<L>(),complex_zero<L>()};
  if(direct) for(int c=0;c<3;++c) { e[c]=ec[c]; h[c]=hc[c]; }
  else {
    modal_cylindrical(ec,phi[p],el,true); modal_cylindrical(hc,phi[p],hl,true);
    modal_rotate(el,rotation,e,true); modal_rotate(hl,rotation,h,true);
  }
  if(cj) {
    MR<L> n[3],length=expansion_zero<L>();
    for(int c=0;c<3;++c) {
      n[c]=normal[p+nt*c];
      length=expansion_add(length,expansion_multiply(n[c],n[c]));
    }
    length=expansion_sqrt(length);
    for(int c=0;c<3;++c) n[c]=expansion_divide(n[c],length);
    for(int c=0;c<3;++c) {
      int a=(c+1)%3,b=(c+2)%3;
      j[c]=complex_scale_double(complex_subtract(complex_scale(h[b],n[a]),
                                                complex_scale(h[a],n[b])),2);
    }
  }
  for(int c=0;c<3;++c) {
    const int i=p+nt*c;
    store_expansion(ce?e[c]:complex_zero<L>(),i,nt*3,er,ei,erc,eic,ere,eie);
    store_expansion(ch?h[c]:complex_zero<L>(),i,nt*3,hr,hi,hrc,hic,hre,hie);
    store_expansion(cj?j[c]:complex_zero<L>(),i,nt*3,jr,ji,jrc,jic,jre,jie);
  }
}
}
