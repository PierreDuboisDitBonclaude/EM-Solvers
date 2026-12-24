# EM Solvers

**Prerequisites:** Install either GNU Octave or MATLAB before using EM Solvers. Neither is included in this package. Tested with GNU Octave 10.3.0 and MATLAB R2025b. These are not minimum version requirements.

Electromagnetic simulation of reflector antennas and perfectly conducting scatterers in GNU Octave and MATLAB. Compute fields from a feed, propagate them between surfaces, solve for coupled currents, and evaluate complex radiation patterns. The functions run without a graphical design application.

[API handbook](API.md) · [Worked examples](API.md#worked-calls) · [Hardware and precision](API.md#hardware-adaptation) · [Source notices](NOTICE.md)

## Radio Telescope Benchmarks

**[English (PDF)](Radio-Telescope-Benchmarks-EN.pdf)** · **[Deutsch (PDF)](Solververgleich-Radioteleskope-DE.pdf)**

Compare EM Solvers results for SMA, ALMA, LLAMA and AtLAST with published reference data. Both editions contain the same 50 pages of comparisons, plots and sources.

## First calculation

**Gaussian phase:** new calls default to `standard_180`. For the earlier sign use `source.phase_reference='drd_legacy'`. See [phase and migration](API.md#gaussian-phase-reference) before combining fields from different sources or versions.

Download or clone the whole repository. Open a fresh GNU Octave or MATLAB session in the directory containing this file. No installer, compiler or GPU is required for the serial example.

On Windows, choose a short extraction path such as `C:\work`. Deeply nested folders can exceed the path limit of some ZIP tools.

```matlab
em_setup();
[result, meta] = em_example();
disp(meta)
```

[The example](em_example.m) illuminates a PEC disk with a 2 GHz Gaussian feed, computes physical-optics currents, and evaluates the scattered far field in 13 directions. It compares a spherical wave expansion with direct summation of the same currents. Agreement checks the field transformation, not the physical accuracy of the disk model.

Run `checks = em_check();` for small serial [execution tests](em_check.m) of the 19 main entry points. The additional coupled Legendre BOR wrapper is listed separately below. The tests do not certify convergence or every backend.

## Dual-reflector design

The [geometry workflow](API.md#dual-reflector-design) constructs **Cassegrain, Gregorian and ring-focus** systems without a GUI. Design the optics, generate both 3D surfaces, then evaluate feed illumination and spillover. These tools are separate from the 19 solver entry points.

```matlab
em_setup();
w = DualReflectorWizard('cassegrain');  % also 'gregorian' or 'ringfocus'
geometry = WizardTo3D(w);
disp(w.optical_points)
```

## Solver catalogue

### Sources, physical optics and diffraction

Physical optics (PO) is a workflow, not a separate function named PO. Combine illumination, induced surface currents and radiation. Add edge diffraction only for physical paths not already included.

| Method | Entry point | Use |
|---|---|---|
| Gaussian beam | [gaussian_source](API.md#gaussian-illumination) | Complex-source-point near field, Gaussian far-field model and induced PEC currents. Check the [phase reference](API.md#gaussian-phase-reference). |
| Green transfer | [green_surface_transfer](API.md#green-transfer) | Direct surface-to-surface propagation, modal transfer on coaxial rings or [experimental contour integration](SOLVER/AXIAL_API.md) for a coaxial Gaussian and an annular conic. |
| Radiation from currents | [farfield_from_currents](API.md#direct-and-analytical-radiation) | Direct integration, optional type-3 nonuniform FFT or [symmetry-checked Bessel integration](SOLVER/AXIAL_API.md). |
| Rotational radiation | [farfield_rotational_bessel](API.md#direct-and-analytical-radiation) | Experimental analytical azimuth integration for complete rings with cylindrical orders m = -1 and +1 only. |
| Physical theory of diffraction (PTD) | [ptd_shore_yaghjian](API.md#edge-diffraction) | Near- or far-field contributions from oriented edges. |
| Coherent combination | [field_combine](API.md#coherent-sum) | Complex weighting and addition of compatible fields. |
| Panelled reflectors | [panel_reflector](API.md#panel-decisions) | Aligned polar panels, closed-surface baseline, narrow gaps, Babinet PO and Johansen PTD. |
| PEC supports | [pec_struts](API.md#support-decisions) | Finite circular members with cylinder, RWG BOR or Legendre BOR models. Separate members are illuminated independently. |

### Spherical wave expansion (SWE)

| Method | Entry point | Use |
|---|---|---|
| Outgoing expansion | [swe_from_currents](API.md#outgoing-expansion-numeric-import-and-synthesis) | Project sampled ring currents onto outgoing spherical waves. |
| Exterior field synthesis | [swe_field](API.md#spherical-waves) | Finite-distance E/H, surface currents, far-field vectors, asymptotic fields at a radius or a full pattern grid. |
| Numerical import | [imported_swe](API.md#spherical-waves) | Reuse coefficient structures or trusted MAT data with known units and normalisation. |
| Local expansion | [local_spherical_transfer](API.md#interior-transfer) | Evaluate a regular expansion inside a source-free target sphere. |

An outgoing expansion is not valid inside its source sphere. For local transfer, all targets must be nearer the expansion centre than the nearest source. [Choosing orders and checking omitted power](API.md#when-fewer-modes-are-enough).

### Integral equations

Body-of-revolution (BOR) methods require a common symmetry axis for the geometry. Off-axis illumination may require many signed modes. For general geometry use the 3D methods.

| Method | Entry point | Use |
|---|---|---|
| Open BOR MoM | [bor_mom_open_pec](API.md#open-and-closed-bor-single-and-coupled) | Open conducting sheet. |
| Closed BOR MoM | [bor_mom_closed_pec](API.md#open-and-closed-bor-single-and-coupled) | Closed conducting body. |
| Coupled open BOR | [bor_mom_open_cluster](API.md#integral-equations) | Interacting coaxial open members. |
| Coupled closed BOR | [bor_mom_closed_cluster](API.md#integral-equations) | Interacting coaxial closed members. |
| Higher-order BOR | [bor_mom_legendre](API.md#legendre-bor) | Legendre meridian basis. The default mode pair is restricted. |
| Coupled higher-order BOR | [bor_mom_legendre_cluster](SOLVER/bor_mom_legendre/bor_mom_legendre_cluster.m) | Additional wrapper for two or more coaxial members. |
| 3D method of moments (MoM) | [mom3d_legendre](API.md#3d-dense-and-multilevel-solves) | Dense electric-field integral equation on PEC patches. |
| Multilevel fast multipole method (MLFMM) | [mlfmm3d_legendre](API.md#3d-dense-and-multilevel-solves) | Hierarchical iterative alternative on the same 3D input. |

## Running a study

Start with the [method selection guide](API.md#select-a-method). Record geometry, excitation, conventions and tolerances before computing. Check weak cross-polar fields separately from peak gain. CPU parallelism, CUDA, scaled arithmetic and extended precision depend on the solver and local build. External libraries are not bundled.

For an AI-assisted run, supply **[API.md](API.md)** as the single handoff document. It contains the data contracts, worked calls, checks and hardware instructions. Keep the rest of the repository available to execute the examples.

## Licensing

EM Solvers is licensed under the [Apache License, Version 2.0](LICENSE) (SPDX: `Apache-2.0`), except where otherwise noted. Third-party components retain their own licences and attribution requirements. See [NOTICE.md](NOTICE.md) for details.
