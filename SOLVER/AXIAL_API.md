# Axial Green transfer and rotational radiation

These are two **opt-in** methods, not a change to direct Green, modal rings,
direct radiation or NUFFT. Add the public folders `green_surface_transfer`,
`farfield_from_currents` and `farfield_rotational_bessel` to the MATLAB/Octave
path. Do not mix copies or add package subfolders recursively. SI units,
peak phasors, exp(+j omega t). Both methods are experimental.

## Analytic secondary to finite-distance targets

The source is an unobstructed, fully illuminated, circular PEC annulus.
This method forms its PO current analytically. It does **not** interpolate
tabulated currents to complex coordinates. The source normal is proportional
to (dz/dx, dz/dy, -1). Write R for the curvature radius, K for the conic
constant. The profile is

    z(r) = vertex_z_m + r^2 / (R + sqrt(R^2 - (1+K) r^2)).

This implementation requires R > 0, K <= -1, 0 < inner < outer <= R, a
centred +Z near-field Gaussian and targets at nonzero radius below the vertex.
The axial distance from the vertex to both feed and targets must exceed half
the annular width. To avoid a near-axis degeneracy we require
k r_in rho_target / hypot(rho_target + r_out, z(r_out) - z_target) > 20.
Use the normal Green API for generic sampled currents, tilted feeds, masks,
blockage, solid disks, near-axis points or other geometries. No edge or
multiple-scattering term is added. No inference of physical visibility.

    c=299792458; f=12e9; mu=4*pi*1e-7;
    p=struct('f',f,'k',2*pi*f/c,'mu_0',mu,'eta_0_imp',mu*c);
    feed=struct('position_xyz_m',[0 0 -3],'rotation_local_to_global',eye(3), ...
        'field_model','gaussian_nearfield_heras_csp','polarization','linear_x', ...
        'taper_db',-8,'taper_angle_deg',18,'radiated_power_w',1);
    profile=struct('vertex_z_m',0,'radius_of_curvature_m',2.2,'conic_constant',-1.6);
    s=struct('feed',feed,'profile',profile,'radial_bounds_m',[.32 .81]);
    t=struct('xyz_m',[1.1 .2 -1.35],'normal_xyz',[0 0 1]);
    o=struct('algorithm','axial_csp_contour','operation','symmetry_check');
    [~,check]=green_surface_transfer(s,t,p,o);
    assert(check.eligible,check.reason);
    o.operation='field'; o.calculate_electric=true;
    o.calculate_magnetic=true; o.calculate_current=true;
    [v,info]=green_surface_transfer(s,t,p,o);

The source schema is exact, with no extra source fields. Feed polarisation:
`linear_x`, `linear_y`, `rhcp`, `lhcp`. Set `s.feed.phase_reference` to
`standard_180` (default) or `drd_legacy`. The first gives the negative of
the second for E, H and J, exactly as in `gaussian_source`. Both use
exp(+j omega t). Do not apply a second sign at the target.
With u=cos(taper angle), the axial beam parameter is
kb = [ln((1+u)/2) - taper_db ln(10)/20] / (1-u), supported here for
0 < kb < 300. Normalization uses 128 Gauss-Legendre nodes over direction
cosine. The sampled solver and this solution use the same PEC law J=2 n x H.
Output: `E_Vpm`, `H_Apm`, `J_Apm` as requested; unit target normals are
required for J. The symmetry precheck covers the analytic domain, not the
backend, the orientation of the target normals or the adequacy of the mesh.

The M-file splits the radial interval at stationary points and integrates
damped rays. The real-source phase cutoff is 40 e-folds. In azimuth the
distance is continued as D=L-i t^2/k with half-range Hermite weights.
Default `radial_order=30`, `angular_order=8` (positive Hermite nodes);
the second run uses 38 and 11. The finer result is returned. The maximum
over targets of the vector change divided by the finer vector norm is recorded
for E,H,J in `info.max_relative_change_E_H_J`. Exceeding
`refinement_tolerance` (default 1e-7) in any requested quantity aborts.
This is not a bound on contour truncation or a far-field convergence test.
Independently refine the target mesh, inspect cross-polar radiation and
verify a representative case against direct transfer.

## Check radiation before choosing the algorithm

On a complete, equally spaced, equally weighted ring about global Z, in
cylindrical components only m=-1,+1 are admitted. The Cartesian components
then use Bessel functions of orders 0,1,2. A circular geometry alone does not
establish current symmetry. The test fits both signed harmonics and uses the
maximum ring-relative residual, default `symmetry_tolerance=1e-10` (at most
1e-8). This does **not** detect undersampling that aliases higher orders into
these two. Repeat with finer azimuth sampling. Never assume a panelled or
obstructed reflector passes. There is no automatic mode removal or fallback.

    phi=(0:31)'*2*pi/32;
    u=struct('xyz_m',[.02*cos(phi) .02*sin(phi) .08+0*phi], ...
        'ring_id',ones(32,1),'J_Apm',[1+cos(2*phi) sin(2*phi) 1i*cos(phi)], ...
        'dS_m2',ones(32,1)*1e-5);
    [~,check]=farfield_from_currents(u,struct(),struct(),struct('operation','symmetry_check'));
    assert(check.eligible,check.reason);
    d=struct('direction_xyz',[0 0 1; .1 .1 1]);
    o=struct('algorithm','rotational_bessel','output','pattern');
    [pattern,details]=farfield_from_currents(u,d,p,o);

Provide consecutive positive ring IDs and at least five samples per ring.
Use explicit `output='pattern'` for E_radiation_V, H_radiation_A.
The general API defaults to `at_radius`; the original standalone
`farfield_rotational_bessel` defaults to `pattern`. Both check eligibility
again when solving. Use the actual target area weights with the current
returned by Green when connecting the two solvers.

## Backends and precision

| backend | precision | requirements |
|---|---|---|
| mcode_serial (default) | fp64_compat, fp64_scaled, double_double, quad_double | Readable MATLAB/Octave reference, no compiler or parallel toolbox |
| native_cpu | fp64_compat | C++17 and OpenMP, optional threads |
| native_cpu | fp64_scaled, double_double, quad_double, mpfr | MPFR at 53, 106, 212 or precision_bits (default 256) bits, with extended exponent range |
| cuda | fp64_compat, fp64_scaled, double_double, quad_double | Windows CUDA toolkit, Visual Studio, matching compiled adapters |

For either example above set `o.backend='mcode_serial'` and, for example,
`o.precision='quad_double'` before the field call. Both extended M kernels
use [DrdAxialNumber](green_surface_transfer/DrdAxialNumber.m), so keep all
three public folders listed at the top on the path. No MEX, CUDA toolkit,
MPFR library or OpenMP runtime is needed on this route. Start with a small
number of targets. For single-worker native use `backend='native_cpu'`
and `threads=1`. Only native CPU accepts `precision='mpfr'`.

Scaled uses one FP64 mantissa with an independent binary exponent for each
real and imaginary part. DD and QD use two and four components respectively
on M-code and CUDA. These are nominal precision classes, not promises of
106 or 212 correct bits after cancellation. MPFR and expansions need not
be bitwise identical. The contour and radiation kernels report their actual
arithmetic via `info.arithmetic` and `info.implementation`, respectively.

Other combinations fail explicitly. Extended arithmetic is **not** an
end-to-end accuracy guarantee: for contour Green, ordinary real FP64 input,
normalization, path planning, quadrature nodes and weights, and the refinement
comparison remain FP64. Extended inputs are rejected there. The
integral, Cartesian projections and J retain the selected precision via
`E_precision_components`, `H_precision_components`, `J_precision_components`.
For Bessel, the geometry and symmetry test uses previews with ring-wise
scaling; extended integration consumes the precision payloads, including
the current Fourier projection, direction normalization, Bessel factors,
phase, transverse projection and optional propagation to a radius.
Carry `J_precision_components` alongside `J_Apm` when chaining the solvers.
Do not pass only the rounded preview. For extended M and CUDA, the
dimensionless Bessel argument x = k rho sin(theta) uses Miller descent
below 96 and a Hankel expansion at and above 96, with the on-axis
limit evaluated explicitly. Phase arguments must not exceed 2^40 rad.
Check availability before requesting a backend. No network access or
automatic installation is required for serial evaluation.

In each interpreter use absolute paths and run `build_axial_contour` and
`build_rotational_bessel` for local Windows CPU builds. FP64 builds can
omit MPFR. For extended builds supply compatible MPFR/GMP headers and
thread-safe Windows DLLs in the locations below before building:

* Green: `green_surface_transfer/+drd_green/+backends/+native_cpu/+mpfr/include`;
  DLLs under its sibling `runtime/windows-x64-threadsafe`.
* Bessel: `farfield_from_currents/+drd_farfield/+backends/+native_cpu/vendor/MPFR/include`;
  DLLs under `+native_cpu/+mpfr/runtime/windows-x64-threadsafe`.

For CUDA add `SOLVER/backends/axial_cuda` by absolute path. Set CUDA_PATH
and, if needed, AXIAL_ARCH (default sm_75). Run `build_axial_cuda(true)`
in the first interpreter, `build_axial_cuda(false)` in the second to reuse
the two DLLs and rebuild only its MEX interfaces. Rerun after changing
source or hardware. Restart before replacing loaded binaries.
The host performs prechecks, contour planning and ring indexing. In CUDA
Compat it also forms ring coefficients and finishes the FP64 projections.
In CUDA scaled/DD/QD the GPU computes the full contour integral and E/H/J,
or forms the weighted ring coefficients and evaluates the complete
radiation field. The latter requires the Green scaled CUDA header at build
time. Rebuild both the adapters and the libraries when upgrading from a
Compat-only build.
