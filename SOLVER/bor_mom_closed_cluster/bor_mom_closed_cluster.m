function [result,info]=bor_mom_closed_cluster(source,target,phys,options)
% Coupled closed PEC bodies of revolution. The direct incident field is not an output.
if nargin<2,target=struct();end
if nargin<3,phys=struct();end
if nargin<4,options=struct();end
started=tic;r=options;op=getopt(r,'operation','solve');r.operation=op;
prec=getopt(r,'precision','fp64_compat');backend=getopt(r,'backend','mcode_serial');
if ~isfield(r,'backend')&&isfield(r,'execution_backend')
    vv={'single_cpu','parallel_cpu','cuda'};bb={'mcode_serial','native_cpu','cuda'};
    j=find(strcmp(vv,r.execution_backend),1);assert(~isempty(j),'Unknown execution backend.');backend=bb{j};
end
assert(any(strcmp(backend,{'mcode_serial','native_cpu','cuda'})),'Unknown BOR cluster backend.');
assert(any(strcmp(prec,{'fp64_compat','fp64_scaled','double_double','quad_double','mpfr'})),'Unknown precision.');
assert(strcmp(prec,'fp64_compat')||(strcmp(prec,'fp64_scaled')&&strcmp(backend,'mcode_serial'))|| ...
    (any(strcmp(prec,{'double_double','quad_double','mpfr'}))&&strcmp(backend,'native_cpu')),'Unsupported precision/backend combination.');
r.precision=prec;
native=strcmp(prec,'fp64_compat')&&~strcmp(backend,'mcode_serial');
if ~isfield(r,'time_convention'),r.time_convention='exp(-iwt)';end
if native
    r.execution_backend='parallel_cpu';if strcmp(backend,'cuda'),r.execution_backend='cuda';end
end
if isfield(options,'execution_backend')&&native,assert(strcmp(options.execution_backend,r.execution_backend),'Conflicting backend settings.');end
illum=struct();
if strcmp(op,'solve'),phys=drd_boc_closed_geometry.vacuum_physics(phys);end
r.closed_thickness_m=getopt(r,'closed_thickness_m',.001);r.closed_offset_sign=getopt(r,'closed_offset_sign',1);
if any(strcmp(op,{'mesh','solve'}))
    [r.members,source.frame]=drd_boc_closed_geometry.members(source,'closed');
    [~,j]=max(cellfun(@(m)max(m.profile_rho_z_m(:,1)),r.members));
    r.meridian_rho_z_m=r.members{j}.profile_rho_z_m;
    r.phys=phys;r.wavelength_m=1;
    if isfield(phys,'f'),r.frequency_hz=phys.f;r.wavelength_m=299792458/phys.f;end
    if strcmp(op,'solve')
        [source,illum]=drd_boc_closed.illumination(source,phys,r);r.incident=source.incident;
        if strcmp(r.incident.type,'electric_field_callback')
            r.incident.type='callback';r.incident.evaluate_e=r.incident.evaluate_E_Vpm;
        elseif strcmp(r.incident.type,'plane_wave')&&isfield(r.incident,'E0_Vpm')&&~isfield(r.incident,'polarization_xyz')
            r.incident.polarization_xyz=r.incident.E0_Vpm;
        end
    end
else
    r.solution=source.solution;
    assert(strcmp(r.solution.kind,'bor_mom_closed_cluster_solution'),'Use a solution from this cluster API.');
    assert(native==isfield(r.solution,'topology'),'Postprocess with the assembly family used to solve.');
    if isfield(options,'member_id')&&~isempty(options.member_id),r.solution=drd_boc_closed_geometry.select_member(r.solution,options.member_id);end
    if strcmp(op,'field'),r.observation_xyz_m=target.xyz_m;elseif strcmp(op,'farfield'),r.direction_xyz=target.direction_xyz;end
end
if native,result=native_cluster(r,'closed');else,result=serial_cluster(r,'closed');end
info=struct('algorithm','coupled_modal_rwg','backend',backend,'precision',prec,'compute_precision','fp64_compat', ...
    'operation',op,'illumination',illum,'elapsed_seconds',toc(started),'assembly_precision','fp64','reconstruction_precision','fp64');
if strcmp(op,'solve'),info.linear_solve_precision=prec;end
end
function v=getopt(s,key,default),v=default;if isfield(s,key)&&~isempty(s.(key)),v=s.(key);end,end
