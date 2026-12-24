function [result,info]=mom3d_legendre(source,target,phys,options)
% Fully three-dimensional free-space PEC EFIE, Cartesian global frame, SI.
% No surface or excitation symmetry is assumed. The serial physics is in core.
if nargin<4,options=struct();end
[result,info]=mom3d_core(source,target,phys,options,[]);
end
