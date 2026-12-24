function [E,src,info]=strut_bor_mom_rwg(A,B,r,illum,p,d,o)
% Local-axis finite-cylinder EFIE with Rao-Wilton-Glisson basis, no strut-to-strut feedback.
R=StrutSet('frame',B-A);L=norm(B-A);
if o.end_caps
    api='bor_mom_closed_pec';corners=[0 0;r 0;r L;0 L];s=[0;r;r+L;2*r+L];
    n=max(ceil(s(end)*o.axial_points/L),ceil(s(end)*o.cap_segments/r));
    t=linspace(0,s(end),n+1).';
    for z=s(2:3).',if min(abs(t-z))>1e-12*max(1,s(end)),t(end+1)=z;end,end
    profile=interp1(s,corners,sort(t),'linear');
else
    api='bor_mom_open_pec';n=o.axial_points;corners=[r 0;r L];profile=[r*ones(n+1,1) linspace(0,L,n+1).'];
end
addpath(fullfile(fileparts(fileparts(fileparts(mfilename('fullpath')))),api));
inc=struct('type','callback','evaluate_e',@electric);
src0=struct('profile_rho_z_m',profile,'incident',inc);
bo=o.bor_options;bo.backend=o.backend;if strcmp(bo.backend,'native_cpu_parallel'),bo.backend='native_cpu';end
% The native modal backend uses exp(-iwt). Conjugate both sides of
% this boundary, including the incident field; public phasors remain exp(+iwt).
bo.precision=o.precision;bo.precision_bits=o.precision_bits;bo.time_convention='exp(-iwt)';
bo.m_values=-o.series_order:o.series_order;bo.phi_count=o.phi_points;bo.rhs_phi_count=o.phi_points;bo.synthesis_phi_count=o.phi_points;
bo.profile_subdivisions=1;bo.meridian_segment_count=n;bo.edge_grading_ratio=1;bo.edge_grading_power=1;bo.operation='solve';
if strcmp(bo.precision,'fp64_compat')&&~strcmp(bo.backend,'mcode_serial'),src0.profile_rho_z_m=corners;end
[sol,info]=feval(api,src0,struct(),p,bo);
assert(isequal(size(profile),size(sol.meridian_rho_z_m))&&max(abs(profile(:)-sol.meridian_rho_z_m(:)))<=1e-11*max(1,L),'BOR mesh differs from the requested strut mesh.');
info.meridian_rho_z_m=profile;
ss=sol.current_surface;
src=struct('xyz_m',ss.x_global*R'+A,'J_Apm',conj(ss.current.j_xyz)*R','dS_m2',ss.integration_weight);
bo.operation='farfield';far=feval(api,struct('solution',sol),struct('direction_xyz',d*R),p,bo);
E=(conj(far.E_far_xyz)*R').*exp(1i*p.k*(d*A'));
    function e=electric(x),f=strut_incident(illum,x*R'+A,p);e=conj(f.E*R);end
end
