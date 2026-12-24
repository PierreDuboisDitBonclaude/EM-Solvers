#pragma once
#include "gaussian_precise_cuda_api.hpp"
#include "../../+core/gaussian_scaled_cuda_real.cuh"
#define GAUSSIAN_PHYSICS_FUNCTION __device__
#include "../../+core/gaussian_analytic_native_core.hpp"
#include <stdexcept>
namespace drd_gaussian_analytic {
template<> __device__ double value(drd_gaussian_device::Real<1> a){return a.value();}
template<> __device__ double value(drd_gaussian_device::Real<2> a){return a.value();}
template<> __device__ double value(drd_gaussian_device::Real<4> a){return a.value();}
template<> __device__ drd_gaussian_device::Real<1> pi_value(){return drd_gaussian_device::Real<1>::pi();}
template<> __device__ drd_gaussian_device::Real<2> pi_value(){return drd_gaussian_device::Real<2>::pi();}
template<> __device__ drd_gaussian_device::Real<4> pi_value(){return drd_gaussian_device::Real<4>::pi();}
}
namespace {
template<int L> __device__ drd_gaussian_device::Real<L> gaussian_read(
    const drd_gaussian_transport::Input& p,int i,int count) {
  using R=drd_gaussian_device::Real<L>;
  R out;
  for(int l=p.limbs-1;l>=0;--l) {
    R term(p.real[i+count*l]);
    if(p.real_exponent) term.v.e+=static_cast<long long>(p.real_exponent[i+p.real_exponent_stride*l]);
    out+=term;
  }
  return out;
}
template<int L> __global__ void gaussian_precise_kernel(GaussianPreciseCudaArgs a) {
  const int index=blockIdx.x*blockDim.x+threadIdx.x;
  if(index>=a.count) return;
  using R=drd_gaussian_device::Real<L>;
  R xyz[3],position[3],rotation[9],normal[3];
  for(int c=0;c<3;++c) {
    xyz[c]=gaussian_read<L>(a.parameter[0],index+a.count*c,a.count*3);
    position[c]=gaussian_read<L>(a.parameter[1],c,3);
    normal[c]=gaussian_read<L>(a.parameter[3],index+a.count*c,a.count*3);
  }
  for(int i=0;i<9;++i) rotation[i]=gaussian_read<L>(a.parameter[2],i,9);
  drd_gaussian_analytic::Inputs<R> input;
  input.xyz=xyz; input.position=position; input.rotation=rotation; input.normal=normal;
  input.taper=gaussian_read<L>(a.parameter[4],0,1);
  input.angle=gaussian_read<L>(a.parameter[5],0,1);
  input.k=gaussian_read<L>(a.parameter[6],0,1);
  input.eta=gaussian_read<L>(a.parameter[7],0,1);
  input.power=gaussian_read<L>(a.parameter[8],0,1);
  input.default_power=a.default_power!=0;
  drd_gaussian_analytic::C<R> fields[9]; input.fields=fields;
  R precise_normalization,precise_power;
  input.normalization_value=&precise_normalization; input.power_value=&precise_power;
  double visible[6][3],normalization,power;
  drd_gaussian_analytic::solve<R>(nullptr,1,nullptr,nullptr,0,0,a.polarization,a.far_field!=0,
      0,0,0,nullptr,nullptr,0,nullptr,a.current!=0,
      visible[0],visible[1],visible[2],visible[3],visible[4],visible[5],&normalization,&power,
      nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,0,nullptr,nullptr,0,nullptr,&input);
  if(index==0) { *a.normalization=normalization; *a.power=power; }
  if(index==0) {
    const R values[2]={precise_normalization,precise_power};
    for(int s=0;s<2;++s) if(a.scalar_parts[s]) {
      drd_gaussian_scaled::Output out{a.scalar_parts[s],nullptr,a.scalar_exponents[s],nullptr,1,L};
      drd_gaussian_scaled::store_real(values[s].v,out,0,false);
    }
  }
  for(int f=0;f<3;++f) {
    drd_gaussian_scaled::Output output{a.parts[2*f],a.parts[2*f+1],a.exponents[2*f],
        a.exponents[2*f+1],a.count*3,L};
    for(int c=0;c<3;++c) {
      const int i=index+a.count*c;
      a.visible[2*f][i]=fields[f*3+c].r.value();
      a.visible[2*f+1][i]=fields[f*3+c].i.value();
      drd_gaussian_scaled::store_real(fields[f*3+c].r.v,output,i,false);
      drd_gaussian_scaled::store_real(fields[f*3+c].i.v,output,i,true);
    }
  }
}
inline void gaussian_cuda_check(cudaError_t s) {
  if(s!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));
}
inline void gaussian_upload(DeviceBuffer<double>& b,const double* p,std::size_t n) {
  if(!p) return;
  if(!b.allocate(n)) throw std::runtime_error("Gaussian precise CUDA allocation failed.");
  gaussian_cuda_check(cudaMemcpy(b.data,p,n*sizeof(double),cudaMemcpyHostToDevice));
}
template<int L> void gaussian_precise_run(const GaussianPreciseCudaArgs& host) {
  auto device=host;
  DeviceBuffer<double> input[9][4],output[6][3],normalization,power;
  DeviceBuffer<double> scalar_parts[2],scalar_exponents[2];
  const int counts[9]={host.count*3,3,9,host.count*3,1,1,1,1,1};
  for(int p=0;p<9;++p) {
    auto& v=device.parameter[p]; const auto& h=host.parameter[p]; int n=counts[p];
    gaussian_upload(input[p][0],h.real,n*h.limbs);
    gaussian_upload(input[p][1],h.imag,n*h.limbs);
    gaussian_upload(input[p][2],h.real_exponent,n*(h.real_exponent_stride?h.limbs:1));
    gaussian_upload(input[p][3],h.imag_exponent,n*(h.imag_exponent_stride?h.limbs:1));
    v.real=input[p][0].data; v.imag=input[p][1].data;
    v.real_exponent=input[p][2].data; v.imag_exponent=input[p][3].data;
  }
  for(int f=0;f<6;++f) {
    for(int j=0;j<3;++j)
      if(!output[f][j].allocate(host.count*3*(j?L:1))) throw std::runtime_error("CUDA output allocation failed.");
    device.visible[f]=output[f][0].data; device.parts[f]=output[f][1].data;
    device.exponents[f]=output[f][2].data;
  }
  if(!normalization.allocate(1)||!power.allocate(1)) throw std::runtime_error("CUDA parameter allocation failed.");
  device.normalization=normalization.data; device.power=power.data;
  for(int s=0;s<2;++s) if(host.scalar_parts[s]) {
    if(!scalar_parts[s].allocate(L)||!scalar_exponents[s].allocate(L))
      throw std::runtime_error("CUDA scalar payload allocation failed.");
    device.scalar_parts[s]=scalar_parts[s].data; device.scalar_exponents[s]=scalar_exponents[s].data;
  }
  gaussian_precise_kernel<L><<<(host.count+31)/32,32>>>(device);
  gaussian_cuda_check(cudaGetLastError()); gaussian_cuda_check(cudaDeviceSynchronize());
  for(int f=0;f<6;++f) {
    gaussian_cuda_check(cudaMemcpy(host.visible[f],device.visible[f],host.count*3*sizeof(double),cudaMemcpyDeviceToHost));
    gaussian_cuda_check(cudaMemcpy(host.parts[f],device.parts[f],host.count*3*L*sizeof(double),cudaMemcpyDeviceToHost));
    gaussian_cuda_check(cudaMemcpy(host.exponents[f],device.exponents[f],host.count*3*L*sizeof(double),cudaMemcpyDeviceToHost));
  }
  gaussian_cuda_check(cudaMemcpy(host.normalization,device.normalization,sizeof(double),cudaMemcpyDeviceToHost));
  gaussian_cuda_check(cudaMemcpy(host.power,device.power,sizeof(double),cudaMemcpyDeviceToHost));
  for(int s=0;s<2;++s) if(host.scalar_parts[s]) {
    gaussian_cuda_check(cudaMemcpy(host.scalar_parts[s],device.scalar_parts[s],L*sizeof(double),cudaMemcpyDeviceToHost));
    gaussian_cuda_check(cudaMemcpy(host.scalar_exponents[s],device.scalar_exponents[s],L*sizeof(double),cudaMemcpyDeviceToHost));
  }
}
}
DRD_EXPORT int gaussian_precise_cuda_run_v2(const GaussianPreciseCudaArgs* args,char* error,int length) {
  try {
    if(args->limbs==1) gaussian_precise_run<1>(*args);
    else if(args->limbs==2) gaussian_precise_run<2>(*args);
    else if(args->limbs==4) gaussian_precise_run<4>(*args);
    else throw std::runtime_error("Unsupported precise Gaussian CUDA arithmetic.");
    return 0;
  } catch(const std::exception& e) {
    if(error && length>0) std::snprintf(error,length,"%s",e.what());
    return 1;
  }
}
