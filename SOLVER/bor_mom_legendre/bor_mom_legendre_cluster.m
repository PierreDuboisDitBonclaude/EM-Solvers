function [out,info]=bor_mom_legendre_cluster(source,target,phys,options)
% Same Galerkin operator, with all members interacting in the same modal solve.
if nargin<4,options=struct();end
if nargin<3,phys=struct();end
if nargin<2,target=struct();end
if ~isfield(source,'solution'),assert(isfield(source,'members')&&numel(source.members)>=2,'Select at least two coaxial members.');end
[out,info]=bor_mom_legendre(source,target,phys,options);
end
