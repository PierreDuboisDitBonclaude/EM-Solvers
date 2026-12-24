
namespace {
template<int LimbCount> __global__ void modal_green_pairs(
    int source_count,int target_count,int target_rings,int mode_count,
    const int *first,const int *modes,const int *selected,
    const MR<LimbCount> *source_xyz,const MR<LimbCount> *target_xyz,
    const MR<LimbCount> *weight,const MR<LimbCount> *target_phi,const MR<LimbCount> *rotation,
    const MC<LimbCount> *mode_current,const MR<LimbCount> *physics,int direct,
    int calculate_electric,int calculate_magnetic,MC<LimbCount> *modal_e,
    MC<LimbCount> *modal_h,int *coincident) {
  const int slot=blockIdx.x*blockDim.x+threadIdx.x;
  if(slot>=target_rings*mode_count) return;
  const int ring=slot%target_rings,mode_index=slot/target_rings;
  if(!selected[mode_index]) return;
  const int target_index=first[ring];
  ExpansionComplex<LimbCount> electric_sum[3] = {
      complex_zero<LimbCount>(), complex_zero<LimbCount>(),
      complex_zero<LimbCount>()};
  ExpansionComplex<LimbCount> magnetic_sum[3] = {
      complex_zero<LimbCount>(), complex_zero<LimbCount>(),
      complex_zero<LimbCount>()};
  const Expansion<LimbCount> pi = pi_expansion<LimbCount>();
  const Expansion<LimbCount> four_pi = expansion_scale(pi, 4.0);
  const Expansion<LimbCount> k =
      physics[1];
  const Expansion<LimbCount> k_squared = expansion_multiply(k, k);
  for (long long source_index = 0; source_index < source_count;
       ++source_index) {
    Expansion<LimbCount> displacement[3];
    Expansion<LimbCount> distance_squared = expansion_zero<LimbCount>();
    for (int component = 0; component < 3; ++component) {
      displacement[component] = expansion_subtract(
          target_xyz[target_index + target_count * component],
          source_xyz[source_index + source_count * component]);
      distance_squared = expansion_add(
          distance_squared,
          expansion_multiply(displacement[component],
                             displacement[component]));
    }
    if (expansion_is_zero(distance_squared)) {
      atomicExch(coincident, 1);
      continue;
    }
    const Expansion<LimbCount> distance =
        expansion_sqrt(distance_squared);
    Expansion<LimbCount> direction[3];
    for (int component = 0; component < 3; ++component)
      direction[component] =
          expansion_divide(displacement[component], distance);
    const Expansion<LimbCount> kr = expansion_multiply(k, distance);
    ExpansionComplex<LimbCount> phase =
        complex_cis(expansion_negate(kr));
    phase = complex_divide_real(phase, four_pi);
    const ExpansionComplex<LimbCount> one_i_kr = {
        expansion_from_double<LimbCount>(1.0), kr};
    ExpansionComplex<LimbCount> g1 = complex_negate(
        complex_multiply(phase, one_i_kr));
    g1 = complex_divide_real(g1, distance_squared);
    ExpansionComplex<LimbCount> gradient[3];
    for (int component = 0; component < 3; ++component)
      gradient[component] = complex_scale(g1, direction[component]);
    ExpansionComplex<LimbCount> current[3];
    for (int component = 0; component < 3; ++component) {
      current[component]=mode_current[(mode_index*source_count+source_index)*3+component];
    }
    const Expansion<LimbCount> area=weight[source_index];
    if (calculate_magnetic) {
      magnetic_sum[0] = complex_add(
          magnetic_sum[0],
          complex_scale(
              complex_subtract(complex_multiply(gradient[1], current[2]),
                               complex_multiply(gradient[2], current[1])),
              area));
      magnetic_sum[1] = complex_add(
          magnetic_sum[1],
          complex_scale(
              complex_subtract(complex_multiply(gradient[2], current[0]),
                               complex_multiply(gradient[0], current[2])),
              area));
      magnetic_sum[2] = complex_add(
          magnetic_sum[2],
          complex_scale(
              complex_subtract(complex_multiply(gradient[0], current[1]),
                               complex_multiply(gradient[1], current[0])),
              area));
    }
    if (calculate_electric) {
      const ExpansionComplex<LimbCount> green =
          complex_divide_real(phase, distance);
      Expansion<LimbCount> second_real = expansion_subtract(
          expansion_from_double<LimbCount>(2.0),
          expansion_multiply(kr, kr));
      const ExpansionComplex<LimbCount> second_factor = {
          second_real, expansion_scale(kr, 2.0)};
      ExpansionComplex<LimbCount> second_derivative =
          complex_multiply(phase, second_factor);
      second_derivative = complex_divide_real(
          second_derivative,
          expansion_multiply(distance_squared, distance));
      const ExpansionComplex<LimbCount> derivative =
          complex_divide_real(g1, distance);
      ExpansionComplex<LimbCount> radial = complex_zero<LimbCount>();
      for (int component = 0; component < 3; ++component)
        radial = complex_add(
            radial, complex_scale(current[component], direction[component]));
      for (int component = 0; component < 3; ++component) {
        const ExpansionComplex<LimbCount> radial_vector =
            complex_scale(radial, direction[component]);
        const ExpansionComplex<LimbCount> transverse =
            complex_subtract(current[component], radial_vector);
        const ExpansionComplex<LimbCount> hessian = complex_add(
            complex_multiply(second_derivative, radial_vector),
            complex_multiply(derivative, transverse));
        const ExpansionComplex<LimbCount> dyadic = complex_add(
            complex_multiply(green, current[component]),
            complex_divide_real(hessian, k_squared));
        electric_sum[component] = complex_add(
            electric_sum[component], complex_scale(dyadic, area));
      }
    }
  }
  ExpansionComplex<LimbCount> electric_factor =
      complex_from_double<LimbCount>(0.0, -1.0);
  electric_factor = complex_scale_double(electric_factor, 2.0);
  electric_factor = complex_scale(electric_factor, pi);
  electric_factor = complex_scale(
      electric_factor, physics[0]);
  electric_factor = complex_scale(
      electric_factor, physics[2]);
  ExpansionComplex<LimbCount> electric[3] = {
      complex_zero<LimbCount>(), complex_zero<LimbCount>(),
      complex_zero<LimbCount>()};

  if(calculate_electric)
    for(int c=0;c<3;++c) electric[c]=complex_multiply(electric_sum[c],electric_factor);
  if(direct) {
    for(int c=0;c<3;++c) { modal_e[slot*3+c]=electric[c]; modal_h[slot*3+c]=magnetic_sum[c]; }
    return;
  }
  MC<LimbCount> el[3],hl[3],ec[3],hc[3];
  modal_rotate(electric,rotation,el,false);
  modal_rotate(magnetic_sum,rotation,hl,false);
  modal_cylindrical(el,target_phi[target_index],ec,false);
  modal_cylindrical(hl,target_phi[target_index],hc,false);
  const MC<LimbCount> phase=complex_cis(expansion_scale(target_phi[target_index],-modes[mode_index]));
  for(int c=0;c<3;++c) {
    modal_e[slot*3+c]=complex_multiply(ec[c],phase);
    modal_h[slot*3+c]=complex_multiply(hc[c],phase);
  }
}
}
