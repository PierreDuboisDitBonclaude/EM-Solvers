function [out,info]=bor_mom_legendre(source,target,phys,o)
% Higher-order PEC EFIE on bodies of revolution. Fields exclude the direct feed.
if nargin<2,target=struct();end
if nargin<3,phys=struct();end
if nargin<4,o=struct();end
clock=tic;root=fileparts(fileparts(mfilename('fullpath')));
if isempty(which('drd_boc_open_geometry.members')),addpath(fullfile(root,'bor_mom_open_cluster'));end
if isempty(which('drd_boc_closed.annular_profile')),addpath(fullfile(root,'bor_mom_closed_cluster'));end
op=value(o,'operation','solve');post=any(strcmp(op,{'farfield','currents','field'}));
if post
    s=source.solution;assert(strcmp(s.kind,'bor_mom_legendre_solution'),'Expected a Legendre BOR solution.');
    orig=s.options;for f=fieldnames(o).',orig.(f{1})=o.(f{1});end;o=orig;
end
o=drd_legendre.options(o);ill=struct();
if post
    assert(strcmp(o.time_convention,s.time_convention),'Cannot change solution phasor convention.');
    out=drd_legendre.core(op,s,target,o);
else
    assert(any(strcmp(op,{'mesh','solve'})),'Unknown Legendre BOR operation.');
    if ~isfield(source,'members')
        source.members={struct('id','reflector','profile_rho_z_m',source.profile_rho_z_m)};
    end
    [members,source.frame]=drd_boc_open_geometry.members(source,o.surface_kind);
    g=drd_legendre.mesh(members,source.frame,o);
    if strcmp(op,'mesh'),out=g;else
        phys=drd_boc_open_geometry.vacuum_physics(phys);
        [source,ill]=drd_boc_open.illumination(source,phys,o);
        assert(isfield(source,'incident'),'Missing incident field.');
        g.phys=phys;g.incident=source.incident;
        out=drd_legendre.core('solve',g,target,o);
    end
end
info=struct('algorithm','fourier_legendre_galerkin_efie','operation',op,'backend',o.backend, ...
    'precision',o.precision,'assembly_precision','fp64','reconstruction_precision','fp64', ...
    'linear_solve_precision',o.precision,'illumination',ill,'elapsed_seconds',toc(clock));
end
function v=value(s,n,d),v=d;if isfield(s,n),v=s.(n);end,end
