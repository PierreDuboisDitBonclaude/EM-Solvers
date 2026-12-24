function [E,src,info]=strut_bor_mom_legendre(A,B,r,illum,p,d,o)
% Finite PEC cylinder, independent local axis. No feedback between noncoaxial struts.
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));addpath(fullfile(root,'bor_mom_legendre'));
R=StrutSet('frame',B-A);L=norm(B-A);bo=o.bor_options;
bo.backend=o.backend;if strcmp(bo.backend,'native_cpu_parallel'),bo.backend='native_cpu';end
bo.precision=o.precision;bo.precision_bits=o.precision_bits;bo.time_convention='exp(+iwt)';
bo.m_values=-o.series_order:o.series_order;bo.rhs_phi_count=o.phi_points;bo.synthesis_phi_count=o.phi_points;
if ~isfield(bo,'phi_count'),bo.phi_count=96;end;bo.phi_count=max(bo.phi_count,o.phi_points);
if o.end_caps
  profile=[0 0;r 0;r L;0 L];counts=[o.cap_segments o.axial_points o.cap_segments];bo.surface_kind='closed';
else,profile=[r 0;r L];counts=o.axial_points;bo.surface_kind='open';end
bo.meridian_segment_count=sum(counts);bo.operation='solve';
member=struct('id','strut','profile_rho_z_m',profile,'piece_elements',counts);
source=struct('members',{{member}},'incident',struct('type','callback','evaluate_e',@electric));
[sol,info]=bor_mom_legendre(source,struct(),p,bo);model=struct('solution',sol);
C=bor_mom_legendre(model,struct(),p,struct('operation','currents'));
src=struct('xyz_m',C.x_global*R.'+A,'J_Apm',C.current.j_xyz*R.','dS_m2',C.integration_weight);
F=bor_mom_legendre(model,struct('direction_xyz',d*R),p,struct('operation','farfield'));
E=(F.E_far_xyz*R.').*exp(1i*p.k*(d*A.'));
info.meridian_rho_z_m=sol.profiles{1};info.relative_residual=sol.diagnostics.modal_relative_residual;
    function e=electric(x),field=strut_incident(illum,x*R.'+A,p);e=field.E*R;end
end
