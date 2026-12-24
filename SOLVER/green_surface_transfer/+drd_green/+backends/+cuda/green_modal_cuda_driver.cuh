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
#include "green_indexed_cuda.cuh"
template<int L> void run_modal_cuda(const GreenModalCudaArgs &a) {
  constexpr int output_limbs=L==0?1:L;
  const int ns=a.ns,nt=a.nt,nr=a.source_rings,tr=a.target_rings,nk=a.kernel_count,nm=a.mode_count;
  if (3LL*nm*std::max(nr,tr)>2147483000LL || 3LL*std::max(nk,std::max(ns,nt))>2147483000LL)
    throw std::runtime_error("Modal CUDA index range exceeded. Reduce block size.");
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
  DeviceBuffer<int> sstart,smember,tstart,tmember;
  {
    const RingMembers sl=indexed_ring_lists(a.source_ring,ns,nr),tl=indexed_ring_lists(a.target_ring,nt,tr);
    modal_upload(sstart,sl.start.data(),sl.start.size()); modal_upload(smember,sl.member.data(),sl.member.size());
    modal_upload(tstart,tl.start.data(),tl.start.size()); modal_upload(tmember,tl.member.data(),tl.member.size());
  }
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
  modal_allocate(coefficients,3*nr*nm); if(L!=0 || a.direct) modal_allocate(current,3*nk*nm);
  modal_allocate(em,3*tr*nm); modal_allocate(hm,3*tr*nm);
  DeviceBuffer<double> visible[6],parts[6],exponents[6];
  for(int f=0;f<6;++f) { modal_allocate(visible[f],3*nt); modal_allocate(parts[f],3*nt*output_limbs); modal_allocate(exponents[f],3*nt*output_limbs); }
  ModalEvents events;
  modal_cuda_check(cudaEventRecord(events.begin));
  const int threads=32;
  modal_geometry<L><<<(ns+threads-1)/threads,threads>>>(ns,sx.data,origin.data,rotation.data,sg.data,sl.data,sp.data);
  modal_geometry<L><<<(nt+threads-1)/threads,threads>>>(nt,tx.data,origin.data,rotation.data,tt.data,tl.data,tp.data);
  indexed_ring_geometry_csr<L><<<(nr+threads-1)/threads,threads>>>(ns,nr,sstart.data,smember.data,sl.data,sp.data,weight.data,rho.data,z.data,area.data,sfirst.data);
  indexed_ring_geometry_csr<L><<<(tr+threads-1)/threads,threads>>>(nt,tr,tstart.data,tmember.data,tl.data,tp.data,target_weight.data,trho.data,tz.data,tarea.data,tfirst.data);
  modal_validate_parameters<L><<<((ns>nt?ns:nt)+threads-1)/threads,threads>>>(ns,nt,weight.data,normal.data,rotation.data,physics.data,a.calculate_j,a.calculate_e,a.direct,coincident.data);
  if(!a.direct) {
    indexed_validate_rings_csr<L><<<(ns+threads-1)/threads,threads>>>(ns,sr.data,sstart.data,smember.data,sl.data,sp.data,weight.data,rho.data,z.data,area.data,sfirst.data,a.geometry_tolerance,coincident.data);
    indexed_validate_rings_csr<L><<<(nt+threads-1)/threads,threads>>>(nt,tg.data,tstart.data,tmember.data,tl.data,tp.data,target_weight.data,trho.data,tz.data,tarea.data,tfirst.data,a.geometry_tolerance,coincident.data);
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
    indexed_fourier_csr<L><<<(nr*nm+threads-1)/threads,threads>>>(ns,nr,nm,sstart.data,smember.data,modes.data,sp.data,rotation.data,jr.data,ji.data,inputs[9].view,coefficients.data);
    modal_selection<L><<<1,1>>>(nr,nm,modes.data,coefficients.data,area.data,a.mode_tolerance,a.automatic_modes,selected.data);
    if constexpr(L==0) {
      indexed_modal_pairs(a,nr,kr.data,tfirst.data,modes.data,selected.data,kphi.data,rotation.data,
        coefficients.data,kxyz.data,tt.data,kw.data,tp.data,em.data,hm.data);
    } else modal_synthesis<L><<<(nk*nm+threads-1)/threads,threads>>>(nk,nr,nm,kr.data,modes.data,selected.data,kphi.data,rotation.data,coefficients.data,current.data);
  }
  if constexpr(L!=0) launch_modal_pairs<L>(a,tfirst.data,modes.data,selected.data,kxyz.data,tt.data,kw.data,tp.data,rotation.data,current.data,physics.data,em.data,hm.data,coincident.data);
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

namespace {
template<int L> void run_modal_spectrum(const GreenModalCudaArgs& a) {
  const int ns=a.ns,nr=a.source_rings,nm=a.mode_count,threads=32;
  constexpr int limbs=L==0?1:L;
  if(static_cast<double>(nr)*nm*3>2147483000.0)
    throw std::runtime_error("Spectrum workspace exceeds indexing range; use a smaller mode group.");
  DevicePayload input[6];
  DeviceBuffer<MR<L>> xyz,weight,origin,rotation,global,local,phi,rho,z,area;
  DeviceBuffer<int> ring,modes,first,invalid;
  DeviceBuffer<double> jr,ji,visible[2],parts[2],exponents[2];
  DeviceBuffer<MC<L>> coefficients;
  auto decode=[&](int slot,const drd_green_transport::Input& p,const double* fallback,int n,DeviceBuffer<MR<L>>& out) {
    input[slot].upload(p,n,fallback);modal_allocate(out,n);
    modal_decode<L><<<(n+threads-1)/threads,threads>>>(n,input[slot].view,input[slot].fallback.data,out.data);
  };
  decode(0,a.parameters.source_xyz,a.sx,3*ns,xyz);
  decode(1,a.parameters.source_weight,a.weight,ns,weight);
  decode(2,a.parameters.origin,a.origin,3,origin);
  decode(3,a.parameters.rotation,a.rotation,9,rotation);
  input[4].upload(a.current,3*ns,nullptr);
  modal_upload(jr,a.jr,3*ns);modal_upload(ji,a.ji,3*ns);
  DeviceBuffer<int> start,members;
  const auto ranges=indexed_ring_lists(a.source_ring,ns,nr);
  modal_upload(start,ranges.start.data(),nr+1);modal_upload(members,ranges.member.data(),ns);
  modal_upload(ring,a.source_ring,ns);modal_upload(modes,a.modes,nm);
  modal_allocate(global,3*ns);modal_allocate(local,3*ns);modal_allocate(phi,ns);
  modal_allocate(rho,nr);modal_allocate(z,nr);modal_allocate(area,nr);modal_allocate(first,nr);
  modal_allocate(invalid,1);modal_cuda_check(cudaMemset(invalid.data,0,sizeof(int)));
  modal_allocate(coefficients,static_cast<std::size_t>(3)*nr*nm);
  for(int f=0;f<2;++f) {
    modal_allocate(visible[f],3*nm);modal_allocate(parts[f],3*nm*limbs);modal_allocate(exponents[f],3*nm*limbs);
    modal_cuda_check(cudaMemset(visible[f].data,0,3*nm*sizeof(double)));
    modal_cuda_check(cudaMemset(parts[f].data,0,3*nm*limbs*sizeof(double)));
    modal_cuda_check(cudaMemset(exponents[f].data,0,3*nm*limbs*sizeof(double)));
  }
  modal_geometry<L><<<(ns+threads-1)/threads,threads>>>(ns,xyz.data,origin.data,rotation.data,global.data,local.data,phi.data);
  modal_validate_parameters<L><<<(ns+threads-1)/threads,threads>>>(ns,0,weight.data,nullptr,rotation.data,nullptr,0,0,0,invalid.data);
  indexed_ring_geometry_csr<L><<<(nr+threads-1)/threads,threads>>>(ns,nr,start.data,members.data,local.data,phi.data,weight.data,rho.data,z.data,area.data,first.data);
  indexed_validate_rings_csr<L><<<(ns+threads-1)/threads,threads>>>(ns,ring.data,start.data,members.data,local.data,phi.data,weight.data,rho.data,z.data,area.data,first.data,a.geometry_tolerance,invalid.data);
  int failed=0;modal_cuda_check(cudaMemcpy(&failed,invalid.data,sizeof(int),cudaMemcpyDeviceToHost));
  if(failed) throw std::runtime_error("Modal spectrum source geometry validation failed.");
  indexed_fourier_csr<L><<<(nr*nm+threads-1)/threads,threads>>>(ns,nr,nm,start.data,members.data,modes.data,phi.data,rotation.data,jr.data,ji.data,input[4].view,coefficients.data);
  modal_spectrum_energy<L><<<(nm+threads-1)/threads,threads>>>(nr,nm,coefficients.data,area.data,
      visible[0].data,visible[1].data,parts[0].data,parts[1].data,exponents[0].data,exponents[1].data);
  modal_cuda_check(cudaGetLastError());modal_cuda_check(cudaDeviceSynchronize());
  for(int f=0;f<2;++f) {
    modal_cuda_check(cudaMemcpy(a.visible[f],visible[f].data,3*nm*sizeof(double),cudaMemcpyDeviceToHost));
    modal_cuda_check(cudaMemcpy(a.parts[f],parts[f].data,3*nm*limbs*sizeof(double),cudaMemcpyDeviceToHost));
    modal_cuda_check(cudaMemcpy(a.exponents[f],exponents[f].data,3*nm*limbs*sizeof(double),cudaMemcpyDeviceToHost));
  }
  for(int m=0;m<nm;++m) a.selected[m]=1;
}
}

DRD_EXPORT int green_modal_cuda_spectrum_v1(const GreenModalCudaArgs* a,char* error,int length) {
  try {
    if(a->limbs==0) run_modal_spectrum<0>(*a);
    else if(a->limbs==1) run_modal_spectrum<1>(*a);
    else if(a->limbs==2) run_modal_spectrum<2>(*a);
    else if(a->limbs==4) run_modal_spectrum<4>(*a);
    else throw std::runtime_error("Unsupported spectrum precision.");
    return 0;
  } catch(const std::exception& e) {
    if(error&&length>0) std::snprintf(error,length,"%s",e.what());return 1;
  }
}

DRD_EXPORT int green_cuda_available_memory_v1(double* bytes) {
  std::size_t available=0,total=0;
  const cudaError_t status=cudaMemGetInfo(&available,&total);
  if(status!=cudaSuccess) return static_cast<int>(status);
  bytes[0]=static_cast<double>(available);bytes[1]=static_cast<double>(total);return 0;
}
