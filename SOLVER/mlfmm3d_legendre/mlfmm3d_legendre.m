function [out,info]=mlfmm3d_legendre(source,target,phys,options)
% Same 3D Legendre EFIE as the direct solver; hierarchical Helmholtz matvec.
if nargin<4,options=struct();end
if isempty(which('mom3d_core')),addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))),'mom3d_legendre'));end
[out,info]=mom3d_core(source,target,phys,options,@mlfmm3d_operator);
end
