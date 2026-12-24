#pragma once
// Stable CSR rings for all precisions. Only plain FP64 may use the packed pair kernels.

struct RingMembers { std::vector<int> start, member; };
inline RingMembers indexed_ring_lists(const int* ring,int n,int rings) {
  RingMembers l; l.start.assign(rings+1,0); l.member.resize(n);
  for(int p=0;p<n;++p) ++l.start[ring[p]+1];
  for(int r=0;r<rings;++r) l.start[r+1]+=l.start[r];
  std::vector<int> fill(l.start.begin(),l.start.end()-1);
  for(int p=0;p<n;++p) l.member[fill[ring[p]]++]=p;   // je Ring aufsteigende Punktnummer
  return l;
}


template<int L> __global__ void indexed_ring_geometry_csr(
    int n,int nr,const int *start,const int *member,const MR<L> *local,const MR<L> *phi,
    const MR<L> *weight,MR<L> *rho,MR<L> *z,MR<L> *area,int *first) {
  const int r=blockIdx.x*blockDim.x+threadIdx.x;
  if(r>=nr) return;
  MR<L> rr=expansion_zero<L>(),zz=rr,ww=rr;
  int count=0,first_index=-1;
  for(int i=start[r];i<start[r+1];++i) {
    const int p=member[i];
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


template<int L> __global__ void indexed_validate_rings_csr(
    int n,const int* ring,const int* start,const int* member,const MR<L>* local,const MR<L>* phi,
    const MR<L>* weight,const MR<L>* rho,const MR<L>* z,const MR<L>* area,const int* first,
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
  for(int i=start[r];i<start[r+1];++i) {
    const int q=member[i];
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


template<int L> __global__ void indexed_fourier_csr(
    int ns,int nr,int nm,const int *start,const int *member,const int *modes,const MR<L> *phi,
    const MR<L> *rotation,const double *jr,const double *ji,drd_green_transport::Input input,MC<L> *coeff) {
  const int index=blockIdx.x*blockDim.x+threadIdx.x;
  if(index>=nr*nm) return;
  const int r=index%nr, mode=modes[index/nr];
  MC<L> sum[3]={complex_zero<L>(),complex_zero<L>(),complex_zero<L>()};
  int count=0;
  for(int i=start[r];i<start[r+1];++i) {
    const int p=member[i];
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


// packed[(b*6+q)*nk+p]: q=0..2 Realteil x,y,z mal Gewicht, q=3..5 Imaginaerteil x,y,z mal Gewicht
__global__ void indexed_synthesis_pack(int nk,int nr,int nb,const int* batch,const int* ring,
    const int* modes,const MR<0>* phi,const MR<0>* rotation,const MC<0>* coeff,
    const MR<0>* weight,double* packed) {
  const long long index=static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;
  if(index>=static_cast<long long>(nk)*nb) return;
  const int p=static_cast<int>(index%nk),b=static_cast<int>(index/nk),m=batch[b];
  MC<0> cyl[3],local[3],global[3];
  MC<0> phase=complex_cis(expansion_scale(phi[p],modes[m]));
  for(int c=0;c<3;++c) cyl[c]=complex_multiply(coeff[(m*nr+ring[p])*3+c],phase);
  modal_cylindrical(cyl,phi[p],local,true);
  modal_rotate(local,rotation,global,true);
  for(int c=0;c<3;++c) {
    packed[(static_cast<std::size_t>(b)*6+c)*nk+p]=global[c].real.limb[0]*weight[p].limb[0];
    packed[(static_cast<std::size_t>(b)*6+c+3)*nk+p]=global[c].imag.limb[0]*weight[p].limb[0];
  }
}

__global__ void indexed_coordinates(int n,const MR<0>* in,double* out) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n) out[i]=in[i].limb[0];
}

// Beobachtungspunkt je Zielring (wie compat_pack_pairs: target[first[r]])
__global__ void indexed_observation(int nt,int tr,const int* first,const MR<0>* target,double* observation) {
  const int r=blockIdx.x*blockDim.x+threadIdx.x;
  if(r<tr) for(int c=0;c<3;++c) observation[r+tr*c]=target[first[r]+nt*c].limb[0];
}


// Gradient-Teil von accumulate_green_source (identische Ausdruecke)
__device__ __forceinline__ void indexed_green_gradient(
    const double observation_x,const double observation_y,const double observation_z,
    const double source_x,const double source_y,const double source_z,
    const double wave_number,double *g) {
    const double delta_x = observation_x - source_x;
    const double delta_y = observation_y - source_y;
    const double delta_z = observation_z - source_z;
    const double distance_squared =
        delta_x * delta_x +
        delta_y * delta_y +
        delta_z * delta_z;
    const double inverse_distance = 1.0 / sqrt(distance_squared);
    const double distance = distance_squared * inverse_distance;
    const double direction_x = delta_x * inverse_distance;
    const double direction_y = delta_y * inverse_distance;
    const double direction_z = delta_z * inverse_distance;
    const double phase = wave_number * distance;
    double sine_value;
    double cosine_value;
    sincos(phase, &sine_value, &cosine_value);
    const double inverse_four_pi_distance_squared =
        0.079577471545947667884441881686257181 *
        inverse_distance * inverse_distance;
    const double g1_real = -(
        cosine_value + phase * sine_value) *
        inverse_four_pi_distance_squared;
    const double g1_imag = -(
        phase * cosine_value - sine_value) *
        inverse_four_pi_distance_squared;
    g[0] = g1_real * direction_x;
    g[1] = g1_imag * direction_x;
    g[2] = g1_real * direction_y;
    g[3] = g1_imag * direction_y;
    g[4] = g1_real * direction_z;
    g[5] = g1_imag * direction_z;
}

// Geometrie-Teil von po_green_electric_f64 (identische Ausdruecke)
// e: 0..2 direction, 3/4 g, 5/6 g2, 7/8 radial_derivative
__device__ __forceinline__ void indexed_green_electric_geometry(
    const double x,const double y,const double z,
    const double sx,const double sy,const double sz,
    const double wave_number,double *e) {
        const double dx = x - sx;
        const double dy = y - sy;
        const double dz = z - sz;
        const double r2 = dx * dx + dy * dy + dz * dz;
        const double inverse_r = 1.0 / sqrt(r2);
        const double r = r2 * inverse_r;
        e[0] = dx * inverse_r; e[1] = dy * inverse_r; e[2] = dz * inverse_r;
        const double phase = wave_number * r;
        double sine_value;
        double cosine_value;
        sincos(phase, &sine_value, &cosine_value);
        const double inverse_four_pi =
            0.079577471545947667884441881686257181;
        const double phase_real = inverse_four_pi * cosine_value;
        const double phase_imag = -inverse_four_pi * sine_value;
        e[3] = phase_real * inverse_r;
        e[4] = phase_imag * inverse_r;
        const double g1_scale = inverse_r * inverse_r;
        const double g1_real = -(
            cosine_value + phase * sine_value) *
            inverse_four_pi * g1_scale;
        const double g1_imag = -(
            phase * cosine_value - sine_value) *
            inverse_four_pi * g1_scale;
        e[7] = g1_real * inverse_r;
        e[8] = g1_imag * inverse_r;
        const double g2_polynomial = 2.0 - phase * phase;
        const double g2_scale = inverse_four_pi *
            inverse_r * inverse_r * inverse_r;
        e[5] = (
            g2_polynomial * cosine_value +
            2.0 * phase * sine_value) * g2_scale;
        e[6] = (
            2.0 * phase * cosine_value -
            g2_polynomial * sine_value) * g2_scale;
}

// Magnetfeld: Thread = (Zielring, Mode im Paket); Quellpunkte [s_begin, s_end) aufsteigend.

template<int RT,int MT,int ST>
__global__ void __launch_bounds__(RT*MT) indexed_pairs_magnetic(
    int nk,int tr,int nb,int s_begin,int s_end,const double* __restrict__ sx,
    const double* __restrict__ obs,const double* __restrict__ packed,double wave_number,
    double* __restrict__ acc) {
  __shared__ double gs[6*ST*RT];
  __shared__ double cs[6*ST*MT];
  const int t=threadIdx.x,ri=t%RT,mi=t/RT;
  const int r=blockIdx.x*RT+ri,b=blockIdx.y*MT+mi;
  const bool active=r<tr && b<nb;
  double sum_x_real=0.0,sum_x_imag=0.0,sum_y_real=0.0,sum_y_imag=0.0,sum_z_real=0.0,sum_z_imag=0.0;
  if(active) {
    const std::size_t o=static_cast<std::size_t>(b)*12*tr+r;
    sum_x_real=acc[o+6*tr]; sum_y_real=acc[o+7*tr]; sum_z_real=acc[o+8*tr];
    sum_x_imag=acc[o+9*tr]; sum_y_imag=acc[o+10*tr]; sum_z_imag=acc[o+11*tr];
  }
  for(int s0=s_begin;s0<s_end;s0+=ST) {
    const int count=min(ST,s_end-s0);
    for(int i=t;i<6*ST*MT;i+=RT*MT) {
      const int s=i%ST,q=(i/ST)%6,m=i/(6*ST),bb=blockIdx.y*MT+m;
      cs[(q*ST+s)*MT+m]=(s<count && bb<nb)?packed[(static_cast<std::size_t>(bb)*6+q)*nk+s0+s]:0.0;
    }
    for(int i=t;i<RT*ST;i+=RT*MT) {
      const int rr=i%RT,s=i/RT,ring=blockIdx.x*RT+rr;
      double g[6]={0.0,0.0,0.0,0.0,0.0,0.0};
      if(s<count && ring<tr)
        indexed_green_gradient(obs[ring],obs[ring+tr],obs[ring+2*tr],
            sx[s0+s],sx[s0+s+nk],sx[s0+s+2*nk],wave_number,g);
#pragma unroll
      for(int q=0;q<6;++q) gs[(q*ST+s)*RT+rr]=g[q];
    }
    __syncthreads();
    if(active) for(int s=0;s<count;++s) {
      const double gradient_x_real=gs[(0*ST+s)*RT+ri],gradient_x_imag=gs[(1*ST+s)*RT+ri];
      const double gradient_y_real=gs[(2*ST+s)*RT+ri],gradient_y_imag=gs[(3*ST+s)*RT+ri];
      const double gradient_z_real=gs[(4*ST+s)*RT+ri],gradient_z_imag=gs[(5*ST+s)*RT+ri];
      const double current_x_real=cs[(0*ST+s)*MT+mi],current_y_real=cs[(1*ST+s)*MT+mi];
      const double current_z_real=cs[(2*ST+s)*MT+mi],current_x_imag=cs[(3*ST+s)*MT+mi];
      const double current_y_imag=cs[(4*ST+s)*MT+mi],current_z_imag=cs[(5*ST+s)*MT+mi];
      // Reihenfolge und Vorzeichen wie accumulate_green_source
      complex_multiply_accumulate(gradient_y_real,gradient_y_imag,current_z_real,current_z_imag,&sum_x_real,&sum_x_imag);
      complex_multiply_accumulate(-gradient_z_real,-gradient_z_imag,current_y_real,current_y_imag,&sum_x_real,&sum_x_imag);
      complex_multiply_accumulate(gradient_z_real,gradient_z_imag,current_x_real,current_x_imag,&sum_y_real,&sum_y_imag);
      complex_multiply_accumulate(-gradient_x_real,-gradient_x_imag,current_z_real,current_z_imag,&sum_y_real,&sum_y_imag);
      complex_multiply_accumulate(gradient_x_real,gradient_x_imag,current_y_real,current_y_imag,&sum_z_real,&sum_z_imag);
      complex_multiply_accumulate(-gradient_y_real,-gradient_y_imag,current_x_real,current_x_imag,&sum_z_real,&sum_z_imag);
    }
    __syncthreads();
  }
  if(active) {
    const std::size_t o=static_cast<std::size_t>(b)*12*tr+r;
    acc[o+6*tr]=sum_x_real; acc[o+7*tr]=sum_y_real; acc[o+8*tr]=sum_z_real;
    acc[o+9*tr]=sum_x_imag; acc[o+10*tr]=sum_y_imag; acc[o+11*tr]=sum_z_imag;
  }
}

// Elektrisches Feld: Rohsummen sum_real[c] -> q=c, sum_imag[c] -> q=3+c (Skalierung omega_mu beim Ablegen)
template<int RT,int MT,int ST>
__global__ void __launch_bounds__(RT*MT) indexed_pairs_electric(
    int nk,int tr,int nb,int s_begin,int s_end,const double* __restrict__ sx,
    const double* __restrict__ obs,const double* __restrict__ packed,double wave_number,
    double* __restrict__ acc) {
  __shared__ double es[9*ST*RT];
  __shared__ double cs[6*ST*MT];
  const int t=threadIdx.x,ri=t%RT,mi=t/RT;
  const int r=blockIdx.x*RT+ri,b=blockIdx.y*MT+mi;
  const bool active=r<tr && b<nb;
  const double inverse_k_squared = 1.0 / (wave_number * wave_number);
  double sum_real[3] = {0.0, 0.0, 0.0};
  double sum_imag[3] = {0.0, 0.0, 0.0};
  if(active) {
    const std::size_t o=static_cast<std::size_t>(b)*12*tr+r;
    for(int c=0;c<3;++c) { sum_real[c]=acc[o+c*tr]; sum_imag[c]=acc[o+(3+c)*tr]; }
  }
  for(int s0=s_begin;s0<s_end;s0+=ST) {
    const int count=min(ST,s_end-s0);
    for(int i=t;i<6*ST*MT;i+=RT*MT) {
      const int s=i%ST,q=(i/ST)%6,m=i/(6*ST),bb=blockIdx.y*MT+m;
      cs[(q*ST+s)*MT+m]=(s<count && bb<nb)?packed[(static_cast<std::size_t>(bb)*6+q)*nk+s0+s]:0.0;
    }
    for(int i=t;i<RT*ST;i+=RT*MT) {
      const int rr=i%RT,s=i/RT,ring=blockIdx.x*RT+rr;
      double e[9]={0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0};
      if(s<count && ring<tr)
        indexed_green_electric_geometry(obs[ring],obs[ring+tr],obs[ring+2*tr],
            sx[s0+s],sx[s0+s+nk],sx[s0+s+2*nk],wave_number,e);
#pragma unroll
      for(int q=0;q<9;++q) es[(q*ST+s)*RT+rr]=e[q];
    }
    __syncthreads();
    if(active) for(int s=0;s<count;++s) {
      const double direction[3]={es[(0*ST+s)*RT+ri],es[(1*ST+s)*RT+ri],es[(2*ST+s)*RT+ri]};
      const double g_real=es[(3*ST+s)*RT+ri],g_imag=es[(4*ST+s)*RT+ri];
      const double g2_real=es[(5*ST+s)*RT+ri],g2_imag=es[(6*ST+s)*RT+ri];
      const double radial_derivative_real=es[(7*ST+s)*RT+ri],radial_derivative_imag=es[(8*ST+s)*RT+ri];
      const double current_real[3]={cs[(0*ST+s)*MT+mi],cs[(1*ST+s)*MT+mi],cs[(2*ST+s)*MT+mi]};
      const double current_imag[3]={cs[(3*ST+s)*MT+mi],cs[(4*ST+s)*MT+mi],cs[(5*ST+s)*MT+mi]};
      double radial_current_real = 0.0;
      double radial_current_imag = 0.0;
      for (int component = 0; component < 3; ++component) {
          radial_current_real += direction[component] *
              current_real[component];
          radial_current_imag += direction[component] *
              current_imag[component];
      }
      for (int component = 0; component < 3; ++component) {
          accumulate_electric_component(
              direction[component],
              current_real[component], current_imag[component],
              radial_current_real, radial_current_imag,
              g_real, g_imag, g2_real, g2_imag,
              radial_derivative_real, radial_derivative_imag,
              inverse_k_squared,
              &sum_real[component], &sum_imag[component]);
      }
    }
    __syncthreads();
  }
  if(active) {
    const std::size_t o=static_cast<std::size_t>(b)*12*tr+r;
    for(int c=0;c<3;++c) { acc[o+c*tr]=sum_real[c]; acc[o+(3+c)*tr]=sum_imag[c]; }
  }
}


__global__ void indexed_store_pairs(int tr,int nb,const int* batch,const int* first,const int* modes,
    const MR<0>* phi,const MR<0>* rotation,const double* acc,double omega_mu,int electric,
    MC<0>* em,MC<0>* hm) {
  const int index=blockIdx.x*blockDim.x+threadIdx.x;
  if(index>=tr*nb) return;
  const int p=index%tr,b=index/tr,mode=batch[b];
  const double* fields=acc+static_cast<std::size_t>(b)*12*tr;
  MC<0> e[3],h[3],el[3],hl[3],ec[3],hc[3];
  for(int c=0;c<3;++c) {
    if(electric) e[c]=complex_from_double<0>(omega_mu * fields[p+tr*(c+3)],-omega_mu * fields[p+tr*c]);
    else e[c]=complex_from_double<0>(fields[p+tr*c],fields[p+tr*(c+3)]);
    h[c]=complex_from_double<0>(fields[p+tr*(c+6)],fields[p+tr*(c+9)]);
  }
  modal_rotate(e,rotation,el,false); modal_rotate(h,rotation,hl,false);
  modal_cylindrical(el,phi[first[p]],ec,false); modal_cylindrical(hl,phi[first[p]],hc,false);
  const MC<0> phase=complex_cis(expansion_scale(phi[first[p]],-modes[mode]));
  for(int c=0;c<3;++c) {
    em[(mode*tr+p)*3+c]=complex_multiply(ec[c],phase);
    hm[(mode*tr+p)*3+c]=complex_multiply(hc[c],phase);
  }
}

template<int RT,int MT,int STH,int STE>
void indexed_launch_pairs(const GreenModalCudaArgs& a,int nk,int tr,int nb,const double* sx,
    const double* obs,const double* packed,double* acc) {
  const dim3 grid((tr+RT-1)/RT,(nb+MT-1)/MT);

  const long long slots=static_cast<long long>(grid.x)*grid.y*RT*MT;
  long long chunk=static_cast<long long>(1.0e9/static_cast<double>(slots>0?slots:1));
  if(chunk<1024) chunk=1024;
  chunk=(chunk/STH)*STH;
  for(long long s=0;s<nk;s+=chunk) {
    const int s_end=static_cast<int>(std::min<long long>(nk,s+chunk));
    if(a.calculate_h)
      indexed_pairs_magnetic<RT,MT,STH><<<grid,RT*MT>>>(nk,tr,nb,static_cast<int>(s),s_end,sx,obs,packed,a.wave_number,acc);
    if(a.calculate_e)
      indexed_pairs_electric<RT,MT,STE><<<grid,RT*MT>>>(nk,tr,nb,static_cast<int>(s),s_end,sx,obs,packed,a.wave_number,acc);
    modal_cuda_check(cudaGetLastError());
    modal_cuda_check(cudaDeviceSynchronize());
  }
}


void indexed_modal_pairs(const GreenModalCudaArgs& a,int nr,const int* kring,const int* first,
    const int* modes,const int* selected,const MR<0>* kphi,const MR<0>* rotation,const MC<0>* coeff,
    const MR<0>* kxyz,const MR<0>* tt,const MR<0>* kw,const MR<0>* tphi,MC<0>* em,MC<0>* hm) {
  const int nk=a.kernel_count,tr=a.target_rings,nt=a.nt;
  std::vector<int> keep(a.mode_count);
  modal_cuda_check(cudaMemcpy(keep.data(),selected,keep.size()*sizeof(int),cudaMemcpyDeviceToHost));
  std::vector<int> list;
  for(int m=0;m<a.mode_count;++m) if(keep[m]) list.push_back(m);
  if(list.empty()) return;
  DeviceBuffer<double> sx,obs,packed,acc;
  DeviceBuffer<int> batch;
  modal_allocate(sx,3*static_cast<std::size_t>(nk)); modal_allocate(obs,3*static_cast<std::size_t>(tr));
  modal_allocate(batch,list.size());
  modal_cuda_check(cudaMemcpy(batch.data,list.data(),list.size()*sizeof(int),cudaMemcpyHostToDevice));
  // Koordinaten der Kernpunkte als double (wie compat_pack_pairs: source[...].limb[0])
  indexed_coordinates<<<static_cast<unsigned>((3LL*nk+127)/128),128>>>(3*nk,kxyz,sx.data);
  indexed_observation<<<(tr+31)/32,32>>>(nt,tr,first,tt,obs.data);
  // Paketgroesse aus freiem Speicher (packed 6*nk + acc 12*tr Doubles je Mode)
  std::size_t free_bytes=0,total_bytes=0;
  modal_cuda_check(cudaMemGetInfo(&free_bytes,&total_bytes));
  const double per_mode=8.0*(6.0*nk+12.0*tr);
  int nb_max=static_cast<int>(0.6*static_cast<double>(free_bytes)/per_mode);
  if(nb_max<1) throw std::runtime_error("Modal CUDA allocation failed. Reduce the source or target block.");
  nb_max=std::min(nb_max,524280);
  if(nb_max>static_cast<int>(list.size())) nb_max=static_cast<int>(list.size());
  modal_allocate(packed,static_cast<std::size_t>(nb_max)*6*nk);
  modal_allocate(acc,static_cast<std::size_t>(nb_max)*12*tr);
  const double omega_mu=(2.0*3.141592653589793238462643383279502884*a.frequency)*a.permeability;
  for(std::size_t b0=0;b0<list.size();b0+=nb_max) {
    const int nb=static_cast<int>(std::min<std::size_t>(nb_max,list.size()-b0));
    const long long work=static_cast<long long>(nk)*nb;
    indexed_synthesis_pack<<<static_cast<unsigned>((work+127)/128),128>>>(nk,nr,nb,batch.data+b0,kring,modes,
        kphi,rotation,coeff,kw,packed.data);
    modal_cuda_check(cudaMemset(acc.data,0,static_cast<std::size_t>(nb)*12*tr*sizeof(double)));
    if(nb>=12) indexed_launch_pairs<8,16,16,16>(a,nk,tr,nb,sx.data,obs.data,packed.data,acc.data);
    else indexed_launch_pairs<16,8,16,16>(a,nk,tr,nb,sx.data,obs.data,packed.data,acc.data);
    indexed_store_pairs<<<(tr*nb+31)/32,32>>>(tr,nb,batch.data+b0,first,modes,tphi,rotation,acc.data,
        omega_mu,a.calculate_e,em,hm);
    modal_cuda_check(cudaGetLastError());
  }
  modal_cuda_check(cudaDeviceSynchronize());
}
