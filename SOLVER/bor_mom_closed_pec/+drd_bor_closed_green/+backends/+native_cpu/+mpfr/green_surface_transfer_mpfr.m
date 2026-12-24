function [field,info]=green_surface_transfer_mpfr(source,target,phys,options)
%GREEN_SURFACE_TRANSFER_MPFR Arbitrary-precision direct Green transfer.
if nargin<4||isempty(options),options=struct();end
algorithm='direct';if isfield(options,'algorithm')&&~isempty(options.algorithm),algorithm=lower(strtrim(char(options.algorithm)));end
if ~isfield(options,'backend_function')||isempty(options.backend_function)
 error('green_surface_transfer:MPFRBackendMissing','The MPFR mode requires the solver-local native CPU backend.');
end
if strcmp(algorithm,'modal_ring')
 [field,info]=options.backend_function(source,target,phys,options);
 return;
elseif ~strcmp(algorithm,'direct')
 [field,info]=drd_bor_closed_green.core.green_surface_transfer_multiprecision_modal(source,target,phys,options,'mpfr');
 return;
end
[field,info]=options.backend_function(source,target,phys,options);
end
