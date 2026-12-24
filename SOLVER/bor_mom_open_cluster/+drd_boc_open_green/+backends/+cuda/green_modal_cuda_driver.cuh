#pragma once
#include "../../+core/green_modal_cuda_core.cuh"
#include "../../+core/green_modal_cuda_pairs.cuh"
#include <string>

namespace {
struct ModalEvents {
  cudaEvent_t begin{},end{};
  ModalEvents() { cudaEventCreate(&begin); cudaEventCreate(&end); }
  ~ModalEvents() { cudaEventDestroy(begin); cudaEventDestroy(end); }
};
inline void modal_cuda_check(cudaError_t status) {
  if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
template<class T> void modal_allocate(DeviceBuffer<T> &buffer,std::size_t count) {
  if(!buffer.allocate(count)) throw std::runtime_error("Modal CUDA allocation failed.");
}
template<class T> void modal_upload(DeviceBuffer<T> &buffer,const T *source,std::size_t count) {
  if(!source) return;
  modal_allocate(buffer,count);
  modal_cuda_check(cudaMemcpy(buffer.data,source,count*sizeof(T),cudaMemcpyHostToDevice));
}
struct DevicePayload {
  DeviceBuffer<double> r,i,re,ie,fallback;
  drd_green_transport::Input view;
  void upload(const drd_green_transport::Input& p,int n,const double* ordinary) {
    view=p;
    modal_upload(r,p.real,n*p.limbs); modal_upload(i,p.imag,n*p.limbs);
    modal_upload(re,p.real_exponent,n*(p.real_exponent_stride?p.limbs:1));
    modal_upload(ie,p.imag_exponent,n*(p.imag_exponent_stride?p.limbs:1));
    modal_upload(fallback,ordinary,n);
    view.real=r.data; view.imag=i.data; view.real_exponent=re.data; view.imag_exponent=ie.data;
  }
};

#include "../../+core/green_compat_cuda_pairs.cuh"
template<int L> void run_modal_cuda(const GreenModalCudaArgs &a) {
  constexpr int output_limbs=L==0?1:L;
  const int ns=a.ns,nt=a.nt,nr=a.source_rings,tr=a.target_rings,nk=a.kernel_count,nm=a.mode_count;
  DeviceBuffer<double> jr,ji;
  DeviceBuffer<MR<L>> sx,tx,weight,target_weight,normal,origin,rotation,physics;
  DevicePayload inputs[11];
  DeviceBuffer<int> sr,tg,modes,kr,ka,ks,selected,coincident,sfirst,tfirst;
  modal_upload(jr,a.jr,3*ns); modal_upload(ji,a.ji,3*ns);
  modal_allocate(sx,3*ns); modal_allocate(tx,3*nt); modal_allocate(weight,ns);
  modal_allocate(target_weight,nt);
  modal_allocate(normal,3*nt); modal_allocate(origin,3); modal_allocate(rotation,9);
  modal_allocate(physics,3);
  auto decode=[&](int slot,const drd_green_transport::Input& p,const double* fallback,int n,MR<L>* out) {
    inputs[slot].upload(p,n,fallback);
    modal_decode<L><<<(n+31)/32,32>>>(n,inputs[slot].view,inputs[slot].fallback.data,out);
  };
  decode(0,a.parameters.source_xyz,a.sx,3*ns,sx.data);
  decode(1,a.parameters.target_xyz,a.tx,3*nt,tx.data);
  decode(2,a.parameters.source_weight,a.weight,ns,weight.data);
  decode(3,a.parameters.normal,a.normal,3*nt,normal.data);
  decode(4,a.parameters.origin,a.origin,3,origin.data);
  decode(5,a.parameters.rotation,a.rotation,9,rotation.data);
  decode(6,a.parameters.frequency,&a.frequency,1,physics.data);
  decode(7,a.parameters.wave_number,&a.wave_number,1,physics.data+1);
  decode(8,a.parameters.permeability,&a.permeability,1,physics.data+2);
  inputs[9].upload(a.current,3*ns,nullptr);
  decode(10,a.parameters.target_weight,a.target_weight,nt,target_weight.data);
  modal_upload(sr,a.source_ring,ns); modal_upload(tg,a.target_ring,nt);
  modal_upload(modes,a.modes,nm); modal_upload(kr,a.kernel_ring,nk);
  modal_upload(ka,a.kernel_azimuth,nk); modal_upload(ks,a.kernel_sizes,nr);
  modal_allocate(selected,nm); modal_allocate(coincident,1);
  modal_allocate(sfirst,nr); modal_allocate(tfirst,tr);
  modal_cuda_check(cudaMemset(coincident.data,0,sizeof(int)));
  DeviceBuffer<MR<L>> sg,sl,sp,tt,tl,tp,rho,z,area,trho,tz,tarea,kxyz,kphi,kw;
  modal_allocate(sg,3*ns); modal_allocate(sl,3*ns); modal_allocate(sp,ns);
  modal_allocate(tt,3*nt); modal_allocate(tl,3*nt); modal_allocate(tp,nt);
  modal_allocate(rho,nr); modal_allocate(z,nr); modal_allocate(area,nr);
  modal_allocate(trho,tr); modal_allocate(tz,tr); modal_allocate(tarea,tr);
  modal_allocate(kxyz,3*nk); modal_allocate(kphi,nk); modal_allocate(kw,nk);
  DeviceBuffer<MC<L>> coefficients,current,em,hm;
  modal_allocate(coefficients,3*nr*nm); modal_allocate(current,3*nk*nm);
  modal_allocate(em,3*tr*nm); modal_allocate(hm,3*tr*nm);
  DeviceBuffer<double> visible[6],parts[6],exponents[6];
  for(int f=0;f<6;++f) { modal_allocate(visible[f],3*nt); modal_allocate(parts[f],3*nt*output_limbs); modal_allocate(exponents[f],3*nt*output_limbs); }
  ModalEvents events;
  modal_cuda_check(cudaEventRecord(events.begin));
  const int threads=32;
  modal_geometry<L><<<(ns+threads-1)/threads,threads>>>(ns,sx.data,origin.data,rotation.data,sg.data,sl.data,sp.data);
  modal_geometry<L><<<(nt+threads-1)/threads,threads>>>(nt,tx.data,origin.data,rotation.data,tt.data,tl.data,tp.data);
  modal_ring_geometry<L><<<(nr+threads-1)/threads,threads>>>(ns,nr,sr.data,sl.data,sp.data,weight.data,rho.data,z.data,area.data,sfirst.data);
  modal_ring_geometry<L><<<(tr+threads-1)/threads,threads>>>(nt,tr,tg.data,tl.data,tp.data,target_weight.data,trho.data,tz.data,tarea.data,tfirst.data);
  modal_validate_parameters<L><<<((ns>nt?ns:nt)+threads-1)/threads,threads>>>(ns,nt,weight.data,normal.data,rotation.data,physics.data,a.calculate_j,a.calculate_e,a.direct,coincident.data);
  if(!a.direct) {
    modal_validate_rings<L><<<(ns+threads-1)/threads,threads>>>(ns,sr.data,sl.data,sp.data,weight.data,rho.data,z.data,area.data,sfirst.data,a.geometry_tolerance,coincident.data);
    modal_validate_rings<L><<<(nt+threads-1)/threads,threads>>>(nt,tg.data,tl.data,tp.data,target_weight.data,trho.data,tz.data,tarea.data,tfirst.data,a.geometry_tolerance,coincident.data);
  }
  int invalid=0;
  modal_cuda_check(cudaGetLastError());
  modal_cuda_check(cudaMemcpy(&invalid,coincident.data,sizeof(int),cudaMemcpyDeviceToHost));
  if(invalid) throw std::runtime_error("Selected-precision CUDA geometry/physics validation failed (mask "+std::to_string(invalid)+").");
  modal_quadrature<L><<<(nk+threads-1)/threads,threads>>>(nk,ns,a.resample,kr.data,ka.data,ks.data,sg.data,sp.data,weight.data,rho.data,z.data,area.data,origin.data,rotation.data,kxyz.data,kphi.data,kw.data);
  if(a.direct) {
    std::vector<int> keep(nm,1);
    modal_cuda_check(cudaMemcpy(selected.data,keep.data(),nm*sizeof(int),cudaMemcpyHostToDevice));
    modal_direct_current<L><<<(ns+threads-1)/threads,threads>>>(ns,jr.data,ji.data,inputs[9].view,current.data);
  } else {
    modal_fourier<L><<<(nr*nm+threads-1)/threads,threads>>>(ns,nr,nm,sr.data,modes.data,sp.data,rotation.data,jr.data,ji.data,inputs[9].view,coefficients.data);
    modal_selection<L><<<1,1>>>(nr,nm,modes.data,coefficients.data,area.data,a.mode_tolerance,a.automatic_modes,selected.data);
    modal_synthesis<L><<<(nk*nm+threads-1)/threads,threads>>>(nk,nr,nm,kr.data,modes.data,selected.data,kphi.data,rotation.data,coefficients.data,current.data);
  }
  launch_modal_pairs<L>(a,tfirst.data,modes.data,selected.data,kxyz.data,tt.data,kw.data,tp.data,rotation.data,current.data,physics.data,em.data,hm.data,coincident.data);
  modal_reconstruct<L><<<(nt+threads-1)/threads,threads>>>(nt,tr,nm,tg.data,modes.data,selected.data,tp.data,rotation.data,normal.data,em.data,hm.data,a.calculate_e,a.calculate_h,a.calculate_j,visible[0].data,visible[1].data,visible[2].data,visible[3].data,visible[4].data,visible[5].data,parts[0].data,parts[1].data,parts[2].data,parts[3].data,parts[4].data,parts[5].data,exponents[0].data,exponents[1].data,exponents[2].data,exponents[3].data,exponents[4].data,exponents[5].data,a.direct);
  modal_cuda_check(cudaGetLastError());
  modal_cuda_check(cudaEventRecord(events.end));
  modal_cuda_check(cudaEventSynchronize(events.end));
  float milliseconds=0;
  modal_cuda_check(cudaEventElapsedTime(&milliseconds,events.begin,events.end));
  a.timing[0]=milliseconds*1e-3;
  int same=0;
  modal_cuda_check(cudaMemcpy(&same,coincident.data,sizeof(int),cudaMemcpyDeviceToHost));
  if(same) throw std::runtime_error("Source and target points must not coincide.");
  for(int f=0;f<6;++f) {
    modal_cuda_check(cudaMemcpy(a.visible[f],visible[f].data,3*nt*sizeof(double),cudaMemcpyDeviceToHost));
    modal_cuda_check(cudaMemcpy(a.parts[f],parts[f].data,3*nt*output_limbs*sizeof(double),cudaMemcpyDeviceToHost));
    modal_cuda_check(cudaMemcpy(a.exponents[f],exponents[f].data,3*nt*output_limbs*sizeof(double),cudaMemcpyDeviceToHost));
  }
  modal_cuda_check(cudaMemcpy(a.selected,selected.data,nm*sizeof(int),cudaMemcpyDeviceToHost));
}
}

DRD_EXPORT int green_modal_cuda_run_v2(const GreenModalCudaArgs *args,char *error,int length) {
  try {
    if(args->limbs==0) run_modal_cuda<0>(*args);
    else if(args->limbs==1) run_modal_cuda<1>(*args);
    else if(args->limbs==2) run_modal_cuda<2>(*args);
    else if(args->limbs==4) run_modal_cuda<4>(*args);
    else throw std::runtime_error("Unsupported compiled CUDA precision.");
    return 0;
  } catch(const std::exception &exception) {
    if(error && length>0) std::snprintf(error,length,"%s",exception.what());
    return 1;
  }
}
