# Source provenance and third-party notices

EM Solvers  
Copyright 2026 EM Solvers contributors

The original source code and documentation of EM Solvers are licensed under the [Apache License, Version 2.0](LICENSE). Third-party components remain subject to their own terms. The following notices apply to the respective components, including copies embedded in other solver modules.

- Earlier project contributions: Copyright 2026 Dual Reflector Designer contributors. Earlier distributions identify the original components as Apache-2.0. This extract separates the numerical routines, removes optional format readers, changes an adapter description and adds independent entry scripts, build instructions and examples. No application is included.
- Gaussian near-field model: all copies of gaussian_beam.m adapt Francesco Lisi's [IdealGaussianSourceFeed in HERAS](https://github.com/Microwave-Antenna-Engineering-Group-HWU/HERAS/blob/3d5bf68ae55e629b1dd018781d5e8fe2d5beb13e/HERAS_tool/Feed/IdealGaussianSourceFeed.m). Changes include vectorisation, coordinate and polarisation conventions, power normalisation and omission of a global phase factor. [Apache-2.0](licenses/HERAS-Apache-2.0.txt). The same licence text applies to the earlier Apache-licensed project contributions.
- Legendre-Gauss quadrature: adapted from [Greg von Winckel](https://www.mathworks.com/matlabcentral/fileexchange/4540), [licence](licenses/LGWT-BSD-2-Clause.txt). High-order routines use [Ignace Bogaert's method, MATLAB reference port by John Burkardt](https://people.sc.fsu.edu/~jburkardt/m_src/gl_fast_rule/gl_fast_rule.html), [MIT terms](licenses/GL-FAST-RULE-MIT.txt). These credits also cover copies within solver namespaces.
- Hansen spherical-wave work: [MIT notice](licenses/Hansen-MIT.txt).
- Adapted CUDA arithmetic in qd_cuda_port.cuh: [QD](https://github.com/BL-highprecision/QD). See [QD licence](SOLVER/ptd_shore_yaghjian/+drd_ptd/+backends/+cuda/QD_LICENSE.txt), also supplied alongside each copy.
- Optional compilers, runtimes, external numerical packages and hardware drivers must be obtained separately under their own terms.
