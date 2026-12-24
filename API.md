# Electromagnetic solvers | API and AI handoff

**Prerequisites:** Install either GNU Octave or MATLAB before using EM Solvers. Neither is included in this package. Tested with GNU Octave 10.3.0 and MATLAB R2025b. These are not minimum version requirements.

[Project overview](README.md) | [Apache License 2.0](LICENSE) | [Third-party notices](NOTICE.md)

Source distribution for GNU Octave or MATLAB. No installer, project files, GUI, external service, trained model or precompiled extension is needed for the serial examples. Keep this tree together. The public entry points are functions, not standalone scripts. The examples below are calls in a fresh session started **in this folder**.

Read this file first. [Start](#start-here) | [Select a method](#select-a-method) | [API directory](#api-directory) | [Mode reduction](#when-fewer-modes-are-enough) | [Panels and supports](#panels-and-supports) | [Hardware](#hardware-adaptation) | [Worked calls](#worked-calls)

## Start here

```matlab
names = em_setup();                        % session paths only
[result, meta] = em_example();              % Gaussian -> PEC current -> SWE -> far field
disp(result.relative_error)
disp(meta.projection.spectrum)
fine = em_example('mcode_serial',7,56,16);
disp(norm(fine.swe_V-result.swe_V,'fro')/norm(fine.swe_V,'fro'))
checks = em_check();                       % run all 19 entry points, may take minutes
```

[em_example.m](em_example.m) is a complete experiment. A 2 GHz Gaussian at z = -0.4 m illuminates a flat PEC disk of radius 0.1 m at z = 0. The incident wave travels towards +z. Surface normals and the observation axis point towards -z. The 13 observations are signed cuts in the xz plane. The result is the **scattered radiation vector** in V, not total gain. No direct feed, rim diffraction or multiple scattering has been added. The direct calculation uses the same weighted currents; it checks projection and synthesis, not the physical accuracy of the current model.

[em_check.m](em_check.m) contains small, runnable inputs for every main API. It exercises paths and finite outputs, not convergence. In particular a tiny fast-multipole test may have no useful far interactions. Do not copy its coarse settings into an engineering analysis.

### Instructions for a human or AI assistant

1. Ask for frequency, geometry, material, excitation including phase and polarisation, frames, desired output, error tolerance and time/memory limits. Distinguish an illustrative example from a user's physical system. Do not invent missing dimensions.
2. Run `version`, `computer`, `which em_setup` and `em_setup`. Use one copy only. Never use `genpath` on package namespaces. Check `which gaussian_source` and `which swe_field`. If the language runtime is missing, explain what is needed and ask before installation.
3. Start with the small serial example. Inspect the returned metadata and compare complex values. Then follow [hardware adaptation](#hardware-adaptation). Do not build, alter system paths, download libraries or reserve a GPU without user approval.
4. Choose the algorithm by geometry and illumination, not speed alone. Record any modal restriction **before** computing. Do not silently substitute precision, omit diffraction or report a fallback as an accelerated run.
5. Keep experiments and output outside the distribution. Save inputs, options, effective backend, compiler and host, grid, frequency, precision, mode list, residuals, elapsed time and complex fields. Report which quantities converged and which did not.

## Data contract

Use SI throughout. Rows are samples. `xyz_m`, `normal_xyz`, `direction_xyz`, `E_Vpm`, `H_Apm` and `J_Apm` are N by 3. Use real unit normals and directions. Fields and currents may be complex. `dS_m2` is an N by 1 quadrature weight **including** the geometric Jacobian. Do not weight twice. Use an orthonormal right-handed local frame. Angles labelled `_deg` use degrees, `_rad` radians. For the complete physical constants structure `p`, see the first lines of [em_example.m](em_example.m); `p.f` is in Hz.

Keep the phase centre, time convention and polarisation basis explicit. The canonical outgoing Hansen model uses exp(-jwt); the 3D integral equation defaults to exp(+iwt). Do not sum those fields as supplied. Convert the complete phasor representation to one convention first. A phase shift or basis rotation is not a fit parameter. Add **complex fields** in one frame, never logarithmic powers.

### Gaussian phase reference

**Default change:** a new Gaussian source, including a standalone call without a phase setting, uses `standard_180`. To reproduce the earlier sign, set `g.phase_reference='drd_legacy'` explicitly. The standard reference multiplies all E, H and induced J phasors of that excitation by -1 relative to legacy. The solver applies this once, including all scaled and extended-precision components. This is not a phase-centre displacement, reversal of propagation or conjugation. Both choices output exp(+j omega t). A negative time convention is not a Gaussian phase option.

Separately, the complex-source-point near-field implementation omits the original HERAS global factor -j so that its far-zone phase agrees with this package's Gaussian far-field model. That choice is already built in. Do not apply a second 90-degree adjustment to reproduce the 180-degree convention.

After the Gaussian example below, compare the references as follows:

```matlab
g.phase_reference='standard_180';
[standard,info]=gaussian_source(g,t,p,near);
g.phase_reference='drd_legacy';
legacy=gaussian_source(g,t,p,near);
assert(isequal(standard.E_Vpm,-legacy.E_Vpm));
g.phase_reference='standard_180';  % restore for subsequent calls
```

Use the same reference for each path from that feed, including `feed.phase_reference` in the wizard and `s.feed.phase_reference` for the axial Green contour. Do not negate fields a second time. Custom Gaussian kernel callbacks must return the legacy kernel sign: the public API handles the reference. Record `info.phase_reference` and `info.time_convention`. A common sign leaves isolated power patterns unchanged, but flipping just one of two coherent contributions changes interference.

Check: for two synthetic 2 GHz RHCP samples the signs of E, H and J were opposite and the complex power flow was identical in the two references for near and far evaluation in MATLAB and Octave. This is a convention regression check, not an accuracy guarantee for other models.

## Select a method

1. Define frequency, coordinate transforms, physical aperture, material, excitation, polarisation, reference power and observation coordinates. Do not infer the feed from a reflector diameter. If a necessary input is missing, ask for it or label a proposed assumption before running.
2. For illuminated PEC surfaces in physical optics, sample the actual surface. Rotate local points into the common frame and translate them; rotate normals and vector components without translation. Use area weights including the surface Jacobian exactly once. Check the normal sign on a known illuminated point. For an incident field and outward normal, the lit-side PEC approximation is J = 2 n cross H. It is not a shadow detector. Establish visibility separately; do not generate illuminated currents on the back of a plate.
3. Use Gaussian illumination at the first reflector, then a Green transfer to the second. Pass the previous surface's positions, currents and area weights as source; the receiving surface supplies its own points and normals. Attach the receiving weights to its new currents, not to the previous ones. For repeated evaluations outside a source sphere consider outgoing spherical waves; for a small target volume inside a source-free sphere consider the local expansion. Otherwise keep direct transfer as a reference. A far-field pattern is not a near-field propagator.
4. Compute the final radiation vector. Add only physically distinct paths (direct, scattered, edge or support) with a common reference. For a support illuminating a reflector, recompute the incident field on that reflector; adding a support far field alone does not include that path. Do not subtract a geometrical shadow a second time. Compare selected directions against direct summation before accelerating.
5. For coupled PEC currents use the integral equations below instead of imposing PO currents. Choose BOR only for a common axis of revolution, including all interacting objects. Otherwise use 3D. Use dense MoM as a small-case check on iterative MLFMM with identical mesh, excitation, basis and convention. A converged iterative residual tests the linear system, not its discretisation.
6. To compare patterns, project complex transverse vectors onto the same declared co/cross basis. For a common far-field coefficient F = r E times a unit phase factor, peak phasors in free space give U = sum(abs(F).^2,2)/(2 eta). Directivity is 4 pi U divided by integrated radiated power; gain uses accepted input power instead. A scattered component alone is not total gain. For cuts without a power reference report relative dB and specify the reference, preferably the same co peak for both polarisations.

## Dual-reflector design

Start with [DualReflectorWizard](DUAL%20REFLECTOR%20WIZARD/DualReflectorWizard.m) for analytical optics. [WizardTo3D](DUAL%20REFLECTOR%20WIZARD/WizardTo3D.m) defines the coordinate frames, reflector surfaces, geometric feed phase centre and boresight. No feed pattern is implied. [DualReflectorWizardIllumination](DUAL%20REFLECTOR%20WIZARD/DualReflectorWizardIllumination.m) uses the source API to estimate secondary illumination and spillover, not the complete antenna pattern.

```matlab
em_setup();
kind = 'cassegrain';  % or 'gregorian', 'ringfocus'
w = DualReflectorWizard(kind);
grid1 = struct('radial_count',16,'azimuth_reference',48,'azimuth_rule','constant');
g = WizardTo3D(w,struct('secondary_discretization',grid1));
m1 = RotationalSymmetricDiscretize(g,[kind '_primary'],grid1);
m2 = RotationalSymmetricDiscretize(g,[kind '_secondary'],grid1);
feed = struct('kind','gaussian_nearfield','frequency_hz',2e9, ...
    'taper_db',-12,'polarization','rhcp','radiated_power_w',1);
illum = DualReflectorWizardIllumination(w,g,feed);
disp(illum.power)
```

For custom optics use `w = DualReflectorWizard(kind,inputs)`. Pass lengths in metres. Inspect `w.inputs`, `w.primary`, `w.secondary` and `w.optical_points` before discretising.

| Input | Meaning |
|---|---|
| main_diameter_m, secondary_diameter_m | Physical aperture diameters. |
| main_focal_ratio | Dimensionless focal ratio. |
| definition_mode | Choose feed_position or feed_half_angle and provide the corresponding value below. |
| feed_position_m | Signed axial output focus for Cassegrain/Gregorian; positive feed-to-primary-vertex distance for ring focus. |
| feed_half_angle_deg | Geometric half-angle from feed to secondary rim. This is not a power taper. |
| main_hole_enabled, main_hole_diameter_m | Centred primary opening for Cassegrain/Gregorian. |

Use the default ID prefix shown above, or substitute your own `id_prefix` from the translator options. The [surface sampler](ANTENNA%20GEOMETRY/RotationalSymmetricDiscretize.m) uses Gauss-Legendre radial weights with periodic azimuth. Use `constant` for uniform ring counts or `sqrt_ring` for the variable square-root rule. Inspect `azimuth_count_per_ring` and check modal sampling on each ring. The example is deliberately small. Refine both reflectors independently.

For the field APIs, map `points_global_m` to `xyz_m`, `normals_global` to `normal_xyz`, `weights_m2` to `dS_m2` and `radial_index` to `ring_id`. Use the correct feed frame and supply the induced currents separately. The wizard feed descriptor above is not a direct gaussian_source input. Other illumination choices are `gaussian_farfield` or `swe` with an outgoing expansion in `feed.model`. The two angular spillover contributions are rescaled to sum to total missed power; the resulting balance is not an independent convergence test.

## API directory

Each name links to the executable entry point. Unless indicated, `o` is a scalar options structure; start with `struct('backend','mcode_serial','precision','fp64_compat')`. Use the named example in [em_check.m](em_check.m) for the exact array construction. An extra output `info` gives execution details where supported.

### Illumination, propagation and radiation

| Call | Inputs and result | Geometry and limits |
|---|---|---|
| [gaussian_source](SOLVER/gaussian_source/gaussian_source.m) `(g,t,p,o)` | `g.position_xyz_m`, `rotation_local_to_global`, `taper_db`, `taper_angle_deg`, `polarization`, `radiated_power_w`, `field_model`, optional [phase_reference](#gaussian-phase-reference). Use `evaluation='near'` and `calculate_current=true` with target normals for PEC `J_Apm`. | Transform points and normals consistently. A waist is not a position-independent angular taper. |
| [green_surface_transfer](SOLVER/green_surface_transfer/green_surface_transfer.m) `(s,t,p,o)` | Weighted surface `s` with positions, J and weights. `algorithm='direct'`, `calculate_electric=true`, `calculate_current=true` for field and induced current at `t`. | Direct: general separated samples. `modal_ring`: coaxial regular rings with IDs. Check modal tails for tilted illumination. Not a singular self interaction solver. |
| [farfield_from_currents](SOLVER/farfield_from_currents/farfield_from_currents.m) `(s,d,p,o)` | `d.direction_xyz`, `d.observation_radius_m`. `algorithm='direct'`, `output='pattern'` returns `E_radiation_V`. | General weighted sample positions. Direct summation is the baseline. |
| [farfield_rotational_bessel](SOLVER/farfield_rotational_bessel/farfield_rotational_bessel.m) `(s,d,p,o)` | Same current and direction data plus `ring_id`. Analytical azimuth integral. | Experimental CPU or CUDA path. Complete horizontal rings about Z **and** cylindrical current reconstructed by m = -1,+1 only. Not a general offset or panel solver. |
| [ptd_shore_yaghjian](SOLVER/ptd_shore_yaghjian/ptd_shore_yaghjian.m) `(edge,t,p,o)` | `mode='near'`: edge positions, normals, inward and edge tangents, direction to source, incident E/H, `dl_m` and `group_id`. Returns diffracted field. | Oriented physical edges; check illumination, sign, endpoint sampling and validity at grazing incidence. Avoid counting a correction twice. |
| [field_combine](SOLVER/field_combine/field_combine.m) `(fields,weights,p,o)` | Cell of compatible field arrays and complex column of coefficients. Combined `payload`. | No symmetry. Same sampling, units, reference and polarisation required. |

### Spherical waves

| Call | Contract | Valid region |
|---|---|---|
| [swe_from_currents](SOLVER/swe_from_currents/swe_from_currents.m) `(s,x,p,o)` | `s.ring_id`; `x.center_xyz_m`, `order_N`, `minimum_sphere_radius_m`. Returns outgoing model with `Q` and `m_values`. | Complete uniformly sampled rings. Enclose every source point. Do not evaluate the outgoing series inside its source sphere. |
| [swe_field](SOLVER/swe_field/swe_field.m) `(model,d,p,o)` | Set `o.operation`: `near` for E/H at `d.xyz_m`; `surface` also uses `d.normal_xyz` for PEC currents; `far_pattern` for radiation vectors along `d.direction_xyz`; `far_at_radius` additionally takes `d.observation_radius_m`; `far_grid` for a (2N+1) by (N+1) Gauss-Legendre pattern grid. | Observation directions need not be symmetric. Use the same centre and frequency. Respect the source sphere. The asymptotic field at a specified radius is not a finite-distance near-field solution. |
| [imported_swe](SOLVER/imported_swe/imported_swe.m) `(entry,p,o)` | Trusted MAT file or structure, e.g. `struct('Q',Q,'minimum_valid_radius_m',r)`. Canonical full array 2 by (2N+1) by N. Signed m runs from -N to N. Returns models and report. | No vendor readers. Sampled complex fields require consistent full-sphere nodes and phase, not a magnitude plot. Do not treat unknown minimum radius as zero. |
| [local_spherical_transfer](SOLVER/local_spherical_transfer/local_spherical_transfer.m) `(s,t,p,o)` | `o.expansion.center_xyz_m`, `order_N`; regular source rings and tagged target positions. Outputs field, local model, info. | Interior expansion only: maximum target radius must be smaller than the nearest source radius about the same centre. |

**Coefficient import.** Give exactly one of `entry.Q` and `entry.Q_prime` in a structure or trusted MAT file. Index both as (polarization, m+N+1, n); set slots with |m|>n to zero. Canonical power-normalized Hansen `Q` uses exp(-j omega t) and power 0.5 sum |Q|^2 in W. For complex numbers expressed in the conjugate basis with the same indices use `entry.coefficient_time_convention='exp(+j*omega*t)'` on ordinary `Q` only. A saved `Q_precision` payload must already be canonical. If a data set instead uses the specific negative-time normalization P = 4 pi sum |Q_prime|^2, pass `struct('Q_prime',raw,'frequency_hz',f,'minimum_valid_radius_m',r)`. Conversion to Q multiplies by sqrt(8 pi) without conjugating. This conversion uses double input; higher synthesis precision cannot recover missing source digits. The field API converts the synthesized E and H to exp(+j omega t). No Gaussian sign adjustment applies to imported fields.

**Sampling.** For a surface of revolution use a meridian quadrature and uniform azimuth. For radius r(u) and height z(u), weight by r times the meridian speed times the parameter weight times 2 pi / Nphi. [GaussLegendreHighOrder](ANTENNA%20GEOMETRY/GaussLegendreHighOrder.m) returns nodes and weights over a specified interval. For a full signed spectrum through M, use at least 2M+1 azimuth samples and increase them independently: unresolved higher orders can alias. For sampled fields distinguish Gauss-Legendre in cos(theta) from equally spaced theta. Keep `mode_policy='all'` where supported. Omitting `max_abs_m` or a manual local `m_values` list is intentional. Check `info.spectrum`. All m through N does **not** prove convergence in N.

Angular helpers: [scaled](SOLVER/high_order_angular_scaled/high_order_associated_legendre_scaled.m) and [double-double](SOLVER/high_order_angular_scaled/high_order_associated_legendre_double_double.m) take `(m_values,n_values,theta)` in radians and return `P,D,V,scaled,diagnostics` for Hansen-normalised angular functions.

### When fewer modes are enough

The full signed set is a conservative starting point, not always necessary. Before a large run, offer a reduced calculation and explain what will be omitted. Obtain approval before restricting modes. This is a workflow, not an automatic power cutoff.

* **Exact symmetry:** A centred, on-axis, linearly polarised Gaussian with a rotationally symmetric envelope on coaxial surfaces can require only `m = -1,+1` in the local cylindrical vector basis. At degree 100, that is two azimuthal orders instead of 201. This can dramatically accelerate independent modal solves, but it does not reduce the required spherical degree to one. Check the actual excitation and every scattering stage. Tilt, offsets, gaps or supports can introduce other orders.
* **Power screening:** For a well-sampled pilot with orthogonal outgoing modes, compute the omitted fraction `sum(P_omitted)/sum(P_all)` using nonnegative radiated powers with the solver's normalisation, both polarisations and all degrees. Require a positive denominator. Do not square raw scaled coefficients or interpret a current FFT as radiated power. Check the power balance separately over a consistent boundary, including relevant loss and spillover. A reduced solve alone cannot measure missing power.
* **Acceptance:** Set tolerances for the requested observables first. Widen the signed mode range, refine angular sampling and check degree independently. Compare complex co- and cross-polar fields over the requested region, including sidelobes and nulls, against the wider run. Small omitted power does not bound local relative error. If unresolved, widen again or restore the full set. Report retained orders, power fraction where measurable, field changes and wall time including the pilot.

### Integral equations

| Call | Problem and required input |
|---|---|
| [bor_mom_open_pec](SOLVER/bor_mom_open_pec/bor_mom_open_pec.m) `(s,t,p,o)` | Open rotational PEC sheet, ordered `profile_rho_z_m` pairs and `incident`. |
| [bor_mom_closed_pec](SOLVER/bor_mom_closed_pec/bor_mom_closed_pec.m) `(s,t,p,o)` | Closed rotational PEC body. Specify the physical closure or thickness, not an arbitrary numerical gap. |
| [bor_mom_open_cluster](SOLVER/bor_mom_open_cluster/bor_mom_open_cluster.m) `(s,t,p,o)` | Coupled open coaxial members. `s.members` is a cell of structures with IDs and profiles; common incident field. |
| [bor_mom_closed_cluster](SOLVER/bor_mom_closed_cluster/bor_mom_closed_cluster.m) `(s,t,p,o)` | Coupled closed coaxial members, including individual closure settings. |
| [bor_mom_legendre](SOLVER/bor_mom_legendre/bor_mom_legendre.m) `(s,t,p,o)` | Higher order meridian basis. Set `surface_kind`, `basis_order`, `geometry_order`, quadratures and signed `m_values`. [Cluster entry](SOLVER/bor_mom_legendre/bor_mom_legendre_cluster.m) requires at least two coaxial members. |
| [mom3d_legendre](SOLVER/mom3d_legendre/mom3d_legendre.m) `(s,t,p,o)` | Direct dense PEC EFIE. `s.patches`, `s.illumination`, `t.direction_xyz`, `p.f`. Result `farfield.E_far_xyz`. |
| [mlfmm3d_legendre](SOLVER/mlfmm3d_legendre/mlfmm3d_legendre.m) `(s,t,p,o)` | Same 3D data, hierarchical operator. Check tree, actual far interactions, iterative residual and field against a smaller direct run. No speed guarantee for small systems. |

BOR requires rotational geometry. A transverse axial plane wave on a coaxial body can use the two signed first harmonics. **The Legendre BOR default is precisely that restricted pair.** For off-axis illumination explicitly increase signed modes and `phi_count`, `rhs_phi_count`, `synthesis_phi_count`. Check the [options](SOLVER/bor_mom_legendre/+drd_legendre/options.m). For arbitrary non-coaxial structures use 3D, not a rotational surrogate. A small algebraic residual does not certify the angular or mesh resolution.

For the 3D methods use [mom3d_geometry](SOLVER/mom3d_legendre/mom3d_geometry.m): `('facets',vertices,faces)` with one-based triangles/quads, `('sphere',radius,n,geometry_order)` or `('reflector',profile,nr,nphi,geometry_order)`. These paths need no design project. The optional aperture helper shares the included radial evaluator. Verify normals and connectivity. Refine mesh, current order, geometry order and regular/near/self quadrature separately.

### Panels and supports

- [panel_reflector](SOLVER/panel_reflector/panel_reflector.m) `(set,source,directions,frequency_hz,options)`. Use [PanelSet](ANTENNA%20GEOMETRY/PanelSet.m) `('create',surface,id,outer_radii,counts,circular_gap_m,radial_gap_m,offset_deg)`. The supplied [profile validator](ANTENNA%20GEOMETRY/RotationalSymmetric.m) accepts a plane, conic, revolved conic arc, polynomial or radial Zernike profile. Use the plane example in `em_check` to build the local frame directly. `source(xyz)` returns incident E, H and propagation direction. Use `mode='auto'`; inspect `regime`, `projected_width_wavelengths`, `history` and complex `E`. This is an aligned polar layout, not independent six-axis panel motion.
- [pec_struts](SOLVER/pec_struts/pec_struts.m) `(set,illum,directions,f,o)`. [StrutSet](ANTENNA%20GEOMETRY/StrutSet.m) `('manual',id,frame,A,B,r)` uses endpoint rows and positive radii. Supply a transverse plane wave with `kind`, `direction`, `E0` or a numerical source dataset. Outputs `E` and `member_fields` are scattered fields, not the direct beam. Finite round members need no common system symmetry. Multiple scattering is not implied by summing their fields.

The numerical helpers under `ANTENNA GEOMETRY` travel with this package. No interactive model, application state or saved project is used.

#### Panel decisions

Use one local Cartesian frame throughout. Give strictly increasing outer radii in metres, one sector count and angular offset in degrees per ring. Circular gaps separate rings; radial gaps separate sectors. The example below uses two rings, not two independent reflectors. The incident callback receives N by 3 points and must return matching rows of complex E (V/m), H (A/m) and real unit propagation vectors ki, including phase at each point. Return fields, not weighted currents. Observations are rows of nonzero real directions.

| Setting | Meaning and default |
|---|---|
| mode, gap_modes | auto selects narrow for projected width divided by wavelength below 0.32 and wide otherwise. This is a model switch, not an accuracy guarantee. Overrides narrow or wide are diagnostic. For per-gap overrides use one cell per gap, empty for no override. Record forced_gap_ids. |
| output, baseline | corrected gives the panelled field. Default baseline panels; monolith builds from the closed surface. With all corrections enabled, compare both routes as a quadrature check. Output monolith gives the closed field alone. Output delta isolates the correction relative to the closed surface, not the antenna pattern. |
| Component outputs | panel_po: uncorrected panel PO. babinet: wide strip plus Babinet term. johansen: wide-edge term. narrow: narrow strip plus correction. Do not add these to an already corrected result. Leave include_babinet, include_johansen and include_narrow true unless isolating a mechanism. |
| order, max_order | Start [8 8 6], limits [64 64 48]. First two orders sample the surface and gap grids; the third integrates the finite edge strip. Keep axis_audit true. Convergence defaults on, relative_tolerance 1e-3 and absolute_tolerance 1e-11. Check weak projected components separately. |
| source_batch, progress | Up to 100000 samples per source batch by default; reduce for memory pressure. Leave progress empty unless supplying a compatible callback. |

#### Support decisions

Each corresponding pair of rows in A and B defines a straight centre line in metres. Use positive radii, not diameters. Express illumination and observations in the same frame; a frame identifier does not transform data. For a plane wave, direction is the propagation vector, not the direction towards the source. Its dot product with E0 must vanish.

| Setting | Meaning and default |
|---|---|
| method | canonical_cylinder is the default local cylinder model. For individual rotational members, bor_mom_rwg or bor_mom_legendre select a current solve; pass method-specific settings in bor_options. No method here solves mutual coupling between separate members. |
| members, member_grid | All members by default. Select distinct one-based indices to isolate paths. Fixed canonical grids use rows [member_id, axial, phi] only with convergence disabled. |
| Resolution | axial_points 32, phi_points 24, series_order 8; max_orders [256 96 24]. end_caps false, cap_segments 2. Check end geometry and method support before comparing to a closed solid. |
| Acceptance | convergence true, relative_tolerance 1e-3, absolute_tolerance 1e-10. Inspect orders, history, detail, member_fields and precision_scope. Test changes in the coherent sum as well as each weak contribution. |

Both entry points return E in V as r exp(+ikr) E. Use mcode_serial and fp64_compat first. For compiled runs select native_cpu_parallel or cuda only after checking the matching extension. Do not mix panel transport_precision and precision. MPFR requires native CPU. Treat a result as internally checked only when both convergence_checked and converged are true. Reaching a limit is not evidence of convergence. Repeat with finer geometry and a denser angular grid before reporting peaks or nulls.

## Hardware adaptation

The reference path is `mcode_serial` with `fp64_compat`. It does not need a compiler. Use a short writable working copy for builds, never install binaries from another machine. Keep the original source copy clean. A build helper is not a package installer.

**Inventory first.** Record OS, architecture, process bitness, runtime version, CPU model and physical cores, available RAM and competing workloads. Windows: `Get-CimInstance Win32_Processor` and `Get-CimInstance Win32_OperatingSystem`. Linux: `lscpu` and `free -h`. For an NVIDIA device, query `nvidia-smi` for load and free VRAM and `nvcc --version` separately. A driver alone is not a working compiler. Ask before using a busy device. If a probe fails, report unknown capacity, not zero.

**Octave OpenMP example.** With a compatible C++ compiler, OpenMP and `mkoctfile` available, start in the root. The optional helper builds only the Gaussian and SWE CPU adapters used here. On Windows it uses relative compiler and temporary object paths. On rebuild start a fresh process to avoid cached modules.

```matlab
em_setup();
em_build_octave();                     % once per host/runtime in a build copy
a = em_example();
[b, meta] = em_example('native_cpu');
delta = norm(b.swe_V-a.swe_V,'fro')/norm(a.swe_V,'fro');
disp(delta)
disp(meta)
```

The direct check in this example intentionally stays serial. On the development Windows machine with Octave 10.3, the example returned a relative complex difference of about 1.5e-15 between native and serial SWE output. This is not a universal bound. On a new machine investigate a difference above 1e-10 here before using the accelerated version.

**MATLAB.** Run the same serial example first. Check `mex.getCompilerConfigurations('C++','Selected')`. If none is selected, ask before configuring `mex -setup C++`. These solver-local entry points target a compatible host compiler; inspect platform-specific flags first. The Gaussian helper uses Windows compiler options. Use the serial path on unsupported hosts.

```matlab
drd_gaussian.backends.native_cpu.fp64_compat.build_gaussian_fp64_compat();
drd_swe_current.backends.native_cpu.fp64_compat.swe_native.build_swe_native();
drd_swe_field.backends.native_cpu.fp64_compat.swe_native.build_swe_native();
```

**Other solver families.** Inspect the module's `build*.m` sources and their includes before building. Use dotted names for package functions, not a recursive search path. Examples: `build_legendre_native`, `build_mom3d_native`, `build_mlfmm3d_native`, `build_rotational_bessel`, `drd_farfield.backends.native_cpu.build_direct_transport`. Panels and struts have separate `precision` subfolders and use `native_cpu_parallel`, not `native_cpu`. Inspect [3D defaults](SOLVER/mom3d_legendre/mom3d_core.m) via `mom3d_legendre([],[],[],struct('operation','defaults'))`. Keep the 3D dense memory guard active. One complex double matrix needs 16 times the squared unknown count in bytes; factorisation, buffers and quadrature add substantial memory. The fast operator also needs memory for near interactions.

**GPU.** No CUDA runtime, driver, PTX or compiled module ships here. Some optional adapters are Windows-specific. Inspect the selected module's `+backends/+cuda` or `native` folder, compiler version, host bridge and kernel sources. The two axial kernels share [a dedicated build](SOLVER/AXIAL_API.md#backends-and-precision). Compare the configured architecture to the actual device compute capability, adjust architecture flags in a build copy, and build the device library and host adapter for the same ABI. Do not copy Windows build commands unchanged to another OS. Validate device selection and actual execution in metadata. Do not assume `backend='cuda'` works for every solver or precision. If headers, toolchain, device memory or parity checks are missing, give the reason and offer the tested CPU route.

**Optional dependencies.** No external development kits or general-purpose numerical libraries are bundled as binaries. For high precision obtain QD, MPFR and GMP separately where requested by the compiler. Some build files expect solver-local `vendor/QD`, `vendor/MPFR` or `+mpfr/include` and runtime locations. Inspect the actual include paths and adapt them to a local installation. The optional NUFFT paths need separately supplied FINUFFT or cuFINUFFT headers, bindings and libraries. Do not assume they are installed. See [component notices](NOTICE.md).

**Precision and timing.** `fp64_scaled` extends range, not mantissa length. `double_double`, `quad_double` and `mpfr` are method-specific. Inspect `compute_precision`, `output_precision`, `precision_io` and the scope of any extended solve. The original open/closed BOR routines can solve the modal system at higher precision while keeping assembly and reconstruction in double. Never infer end-to-end precision from an option name. Benchmark a fixed case with one thread and then more physical cores. Avoid multiplying OpenMP and BLAS thread counts. Compare end-to-end times including transfers, setup, assembly and synthesis; report build and warm-cache times separately.

## Verification and release scope

- The disk example on serial CPU returned relative complex errors versus direct radiation of approximately 4.18e-7 (5 rings, 48 azimuths, N=12) and 1.31e-10 (7, 56, N=16). This varies several settings together. For a convergence study vary one at a time and include at least two refinements. Record both changes between grids and errors against an independent reference when available.
- Verify co and cross components, complex phase and power separately. Use an absolute floor relative to a stated reference near nulls. Distinguish interpolated values from observations. State what was excluded or held fixed.
- The serial smoke suite was exercised on Windows with both runtimes. It is not a qualification of every backend, file format or precision. Only trusted numeric MAT inputs and in-memory structures are in scope for the wave importer.
- For a reproducible question give an assistant this file, the chosen solver, physical inputs, tolerance and allowed resources. A good first prompt: “Read API.md, run the serial disk example, report the actual spectrum and direct comparison, inspect my available hardware, and propose the smallest verified build. Ask before installing anything or using my GPU.”

## Worked calls

These blocks reproduce the 19 entry checks in [em_check.m](em_check.m). Run them sequentially. Results stores small signatures only; each solver call returns its full output before the next assignment. All resolutions are illustrative.

### Shared inputs

Run the blocks in order in a fresh session. The frequency is 2 GHz. The physical constants are shared; rebuild all frequency-dependent values when changing f.

```matlab
em_setup();
c=299792458; mu=4*pi*1e-7; f=2e9; k=2*pi*f/c;
p=struct('f',f,'c',c,'k',k,'lambda',c/f,'mu_0',mu,'eps_0',1/(mu*c*c),...
    'epsilon_0',1/(mu*c*c),'eta_0_imp',mu*c,'eta_0_admit',1/(mu*c));
o=struct('backend','mcode_serial','precision','fp64_compat');
```

### Gaussian illumination

The rotation columns are local axes in global coordinates. This example computes induced PEC current at two points.

```matlab
g=struct('position_xyz_m',[0 0 0],'rotation_local_to_global',eye(3),...
    'taper_db',-12,'taper_angle_deg',12,'polarization','rhcp','radiated_power_w',1,...
    'field_model','gaussian_nearfield_heras_csp');
t=struct('xyz_m',[.02 .01 .9;.03 -.02 1.2],'normal_xyz',[0 0 -1;0 0 -1]);
near=o;near.evaluation='near';near.calculate_current=true;
a=gaussian_source(g,t,p,near);
results.gaussian_source=a.J_Apm;
```

### Ring and observations

A synthetic ring, not the previous two points. The constant Cartesian current has only first harmonics in cylindrical components.

```matlab
phi=(0:15)'*2*pi/16;
s=struct('xyz_m',[.02*cos(phi),.02*sin(phi),.03*ones(16,1)],...
    'J_Apm',repmat([1 .3i 0],16,1),'dS_m2',ones(16,1)*1e-4,'ring_id',ones(16,1));
d=struct('direction_xyz',[0 0 1;.1 0 sqrt(.99)],'observation_radius_m',1);
```

### Green transfer

For an **analytic** axial near-field Gaussian and an annular conic source, see [axial contour transfer and Bessel radiation](SOLVER/AXIAL_API.md). Select `algorithm='axial_csp_contour'` explicitly. This is not a replacement for `modal_ring` on sampled currents. Use `operation='symmetry_check'` on that analytic source first. The same operation on `farfield_from_currents` checks sampled ring geometry **and** current symmetry without computing a pattern. Inspect `info.eligible` and `info.reason`, then use `algorithm='rotational_bessel'` if appropriate.

Both axial methods support `fp64_compat`, `fp64_scaled`, `double_double` and `quad_double` on `mcode_serial`, `native_cpu` and `cuda`. For a compiler-free reference use `em_setup`, then `o.backend='mcode_serial'; o.precision='double_double';` and start with a small mesh. Preserve `J_precision_components` on the radiation source. MPFR is native CPU only. See the [precision limits](SOLVER/AXIAL_API.md#backends-and-precision) for geometry, refinement and quadrature.

Use separated target points. To continue a chain, pair the returned J_Apm with the target geometry and its own area weights.

```matlab
go=o;go.algorithm='direct';go.calculate_electric=true;go.calculate_current=true;
a=green_surface_transfer(s,t,p,go);results.green_surface_transfer=a.J_Apm;
```

### Direct and analytical radiation

The two calls use the same ring. Refine azimuth before interpreting a difference between the sampled sum and analytical integral.

```matlab
fo=o;fo.algorithm='direct';fo.output='pattern';
a=farfield_from_currents(s,d,p,fo);results.farfield_from_currents=a.E_radiation_V;
b=farfield_rotational_bessel(s,d,p,o);results.farfield_rotational_bessel=b.E_radiation_V;
```

### Coherent sum

The scalar example gives 1+2i. Replace the scalars with matching arrays and the weights with your complex excitation coefficients.

```matlab
v=field_combine({1,2},[1;1i],p,o);results.field_combine=v.payload;
```

### Outgoing expansion, numeric import and synthesis

This round trip tests the coefficient array only. Retain the original centre, convention and validity radius for physical reuse.

```matlab
x=struct('center_xyz_m',[0 0 0],'order_N',6,'minimum_sphere_radius_m',.037);
model=swe_from_currents(s,x,p,o);results.swe_from_currents=model.Q;
model2=imported_swe(struct('Q',model.Q),p,o);results.imported_swe=model2.Q;
ev=o;ev.operation='far_pattern';
a=swe_field(model,d,p,ev);results.swe_field=a.E_radiation_V;
```

### Interior transfer

Both test points lie inside the nearest source radius. Do not extrapolate the interior expansion across a source.

```matlab
lo=o;lo.expansion=struct('center_xyz_m',[0 0 0],'order_N',6);
a=local_spherical_transfer(s,struct('xyz_m',[.001 0 .002;.002 .001 .003],'ring_id',[1;2]),p,lo);
results.local_spherical_transfer=a.E_Vpm;
```

### Edge diffraction

The tangent points along increasing azimuth. Replace all incident samples together when changing illumination.

```matlab
edge=struct('xyz_m',s.xyz_m,'normal_xyz',repmat([0 0 1],16,1),...
    'inward_tangent_xyz',[-cos(phi),-sin(phi),zeros(16,1)],...
    'edge_tangent_xyz',[-sin(phi),cos(phi),zeros(16,1)],...
    'direction_to_source_xyz',repmat([0 0 -1],16,1),...
    'incident_E_Vpm',repmat([1 .2i 0],16,1),'incident_H_Apm',repmat([-.2i 1 0]/p.eta_0_imp,16,1),...
    'dl_m',ones(16,1)*2*pi*.02/16,'group_id',ones(16,1));
eo=o;eo.mode='near';a=ptd_shore_yaghjian(edge,t,p,eo);results.ptd_shore_yaghjian=a.E_Vpm;
fprintf('Field and wave checks complete.\n');
```

### Panel geometry and scattering

The deliberately fixed coarse grid below checks execution only. For refinement replace po with struct() before the call and inspect the convergence flags.

```matlab
surf=struct('id','m','name','mirror','coordinate_system_id','world','profile',struct('kind','plane'),...
    'rim',struct('outer',struct('kind','circle','radius_m',.14)),'reference',struct('mode','vertex'),...
    'orientation',struct('surface_1_normal_sign',1,'active_surface',1));
pan=PanelSet('create',surf,'test',[.06 .14],[1 2],.014,.003,[0 9]);
pw=@(r)panel_plane_wave(r,f,[0 0 -1],[1 .3i 0]);
po=struct('order',[2 2 2],'max_order',[2 2 2],'backend','mcode_serial','convergence',false);
a=panel_reflector(pan,pw,d.direction_xyz,f,po);results.panel_reflector=a.E;
```

### Round support scattering

One member along X with radius 3 mm. Replace the final options structure with struct() to exercise default refinement.

```matlab
struts=StrutSet('manual','test','world',[0 0 0],[.1 0 0],.003);
inc=struct('kind','plane_wave','direction',[0 0 -1],'E0',[1 0 0]);
a=pec_struts(struts,inc,d.direction_xyz,f,struct('convergence',false,'axial_points',6,'phi_points',8));
results.pec_struts=a.E;
fprintf('Panel and strut checks complete.\n');
```

### Open and closed BOR, single and coupled

The loop evaluates four named APIs. The two profiles share an axis; the closed example adds thickness. Preserve the full output a before the next iteration when retaining solutions.

```matlab
bo=struct('backend','mcode_serial','phi_count',8,'rhs_phi_count',8,'synthesis_phi_count',16,...
    'meridian_segment_count',6,'quadrature_order',2,'field_quadrature_order',2,...
    'singular_quadrature_order',3,'near_quadrature_order',3,'time_convention','exp(-iwt)');
wave=struct('type','plane_wave','direction_xyz',[0 0 -1],'polarization_xyz',[1 0 0],'amplitude',1);
m=struct('id','A','profile_rho_z_m',[.011 .001;.027 .003;.045 .008],...
    'options',struct('closed_thickness_m',.006,'closed_offset_sign',1));
m2=m;m2.id='B';m2.profile_rho_z_m(:,2)=.055-m.profile_rho_z_m(:,2);
for kind={'open','closed'}
    name=['bor_mom_' kind{1} '_pec'];
    a=feval(name,struct('profile_rho_z_m',m.profile_rho_z_m,'incident',wave),struct(),p,bo);
    results.(name)=a.diagnostics.modal_relative_residual;
    name=['bor_mom_' kind{1} '_cluster'];
    a=feval(name,struct('members',{{m,m2}},'incident',wave),struct(),p,bo);
    results.(name)=a.diagnostics.modal_relative_residual;
end
```

### Legendre BOR

The endpoints are explicitly on axis. For the coupled variant call bor_mom_legendre_cluster with a source containing a cell array of at least two coaxial members instead of one profile, and a common incident field.

```matlab
h=linspace(0,pi,21)';q=.05*[sin(h) cos(h)];q([1 end],1)=0;
wave=struct('type','plane_wave','direction_xyz',[0 0 -1],'E0_Vpm',[1 0 0]);
src=struct('profile_rho_z_m',q,'incident',wave);
bo=struct('surface_kind','closed','meridian_segment_count',4,'basis_order',2,'backend','mcode_serial',...
    'phi_count',16,'rhs_phi_count',8,'quadrature_order',3,'near_quadrature_order',4,'singular_quadrature_order',5);
a=bor_mom_legendre(src,struct(),struct('f',f),bo);
results.bor_mom_legendre=a.diagnostics.modal_relative_residual;
fprintf('BOR checks complete.\n');
```

### 3D dense and multilevel solves

Use identical patches and directions. The example disables error estimation for execution testing; refine the mesh and basis and tighten iterative tolerances separately for a benchmark.

```matlab
P=mom3d_geometry('sphere',.05,1,2);src=struct('patches',{P},'illumination',inc);
mo=struct('basis_order',1,'q',3,'near_q',4,'self_q',5,'estimate_error',false,'backend','mcode_serial');
for name={'mom3d_legendre','mlfmm3d_legendre'}
    a=feval(name{1},src,struct('direction_xyz',d.direction_xyz),struct('f',f),mo);
    results.(name{1})=a.farfield.E_far_xyz;
end
```
