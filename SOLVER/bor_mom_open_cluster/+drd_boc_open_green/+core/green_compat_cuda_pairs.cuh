#pragma once

template<int L> void launch_modal_pairs(const GreenModalCudaArgs& a,
    const int* first,const int* modes,const int* selected,const MR<L>* sx,
    const MR<L>* tx,const MR<L>* weight,const MR<L>* phi,const MR<L>* rotation,
    const MC<L>* current,const MR<L>* physics,MC<L>* em,MC<L>* hm,int* error) {
  const int slots=a.target_rings*a.mode_count;
  modal_green_pairs<L><<<(slots+31)/32,32>>>(a.kernel_count,a.nt,a.target_rings,
      a.mode_count,first,modes,selected,sx,tx,weight,phi,rotation,current,physics,
      a.direct,a.calculate_e,a.calculate_h,em,hm,error);
}

__global__ void compat_pack_pairs(int ns,int nt,int nr,int mode,const int* first,
    const MR<0>* source,const MR<0>* target,const MR<0>* weight,
    const MC<0>* current,double* xyz,double* observation,double* weighted) {
  const int p=blockIdx.x*blockDim.x+threadIdx.x;
  if(p<ns) for(int c=0;c<3;++c) {
    xyz[p+ns*c]=source[p+ns*c].limb[0];
    const MC<0> j=current[(mode*ns+p)*3+c];
    weighted[p+ns*c]=j.real.limb[0]*weight[p].limb[0];
    weighted[p+ns*(c+3)]=j.imag.limb[0]*weight[p].limb[0];
  }
  if(p<nr) for(int c=0;c<3;++c)
    observation[p+nr*c]=target[first[p]+nt*c].limb[0];
}

__global__ void compat_store_pairs(int nr,int mode,const int* first,const int* modes,
    const MR<0>* phi,const MR<0>* rotation,const double* fields,MC<0>* em,MC<0>* hm) {
  const int p=blockIdx.x*blockDim.x+threadIdx.x;
  if(p>=nr) return;
  MC<0> e[3],h[3],el[3],hl[3],ec[3],hc[3];
  for(int c=0;c<3;++c) {
    e[c]=complex_from_double<0>(fields[p+nr*c],fields[p+nr*(c+3)]);
    h[c]=complex_from_double<0>(fields[p+nr*(c+6)],fields[p+nr*(c+9)]);
  }
  modal_rotate(e,rotation,el,false); modal_rotate(h,rotation,hl,false);
  modal_cylindrical(el,phi[first[p]],ec,false); modal_cylindrical(hl,phi[first[p]],hc,false);
  const MC<0> phase=complex_cis(expansion_scale(phi[first[p]],-modes[mode]));
  for(int c=0;c<3;++c) {
    em[(mode*nr+p)*3+c]=complex_multiply(ec[c],phase);
    hm[(mode*nr+p)*3+c]=complex_multiply(hc[c],phase);
  }
}

template<> inline void launch_modal_pairs<0>(const GreenModalCudaArgs& a,
    const int* first,const int* modes,const int* selected,const MR<0>* sx,
    const MR<0>* tx,const MR<0>* weight,const MR<0>* phi,const MR<0>* rotation,
    const MC<0>* current,const MR<0>*,MC<0>* em,MC<0>* hm,int*) {
  if(a.direct) throw std::runtime_error("Compat direct retains its historical entry point.");
  const int ns=a.kernel_count,nr=a.target_rings;
  DeviceBuffer<double> xyz,observation,weighted,fields;
  modal_allocate(xyz,3*ns); modal_allocate(observation,3*nr);
  modal_allocate(weighted,6*ns); modal_allocate(fields,12*nr);
  std::vector<int> keep(a.mode_count);
  modal_cuda_check(cudaMemcpy(keep.data(),selected,keep.size()*sizeof(int),cudaMemcpyDeviceToHost));
  // Selection is GPU-computed. Only the kernel launch plan returns to the host.
  for(int m=0;m<a.mode_count;++m) if(keep[m]) {
    compat_pack_pairs<<<((ns>nr?ns:nr)+31)/32,32>>>(ns,a.nt,nr,m,first,sx,tx,
        weight,current,xyz.data,observation.data,weighted.data);
    modal_cuda_check(cudaMemset(fields.data,0,12*nr*sizeof(double)));
    double* const o=observation.data;
    double* const x=xyz.data;
    double* const j=weighted.data;
    double* const f=fields.data;
    if(a.calculate_h)
      po_green_direct_f64<<<(nr+127)/128,128>>>(o,o+nr,o+2*nr,x,x+ns,x+2*ns,
          j,j+3*ns,j+ns,j+4*ns,j+2*ns,j+5*ns,a.wave_number,ns,nr,
          f+6*nr,f+9*nr,f+7*nr,f+10*nr,f+8*nr,f+11*nr);
    if(a.calculate_e)
      po_green_electric_f64<<<(nr+127)/128,128>>>(o,o+nr,o+2*nr,x,x+ns,x+2*ns,
          j,j+3*ns,j+ns,j+4*ns,j+2*ns,j+5*ns,a.wave_number,
          (2.0*3.141592653589793238462643383279502884*a.frequency)*a.permeability,
          ns,nr,f,f+3*nr,f+nr,f+4*nr,f+2*nr,f+5*nr);
    compat_store_pairs<<<(nr+31)/32,32>>>(nr,m,first,modes,phi,rotation,f,em,hm);
  }
  modal_cuda_check(cudaGetLastError());
  modal_cuda_check(cudaDeviceSynchronize());
}
