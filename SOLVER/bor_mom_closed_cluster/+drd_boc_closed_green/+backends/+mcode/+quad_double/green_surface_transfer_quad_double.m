function [field, info] = green_surface_transfer_quad_double(source, target, phys, options)
%GREEN_SURFACE_TRANSFER_QUAD_DOUBLE Four-limb direct dyadic Green solver.
if nargin < 4 || isempty(options), options = struct(); end
if ~strcmp(algorithm(options), 'direct')
    [field, info] = drd_boc_closed_green.core.green_surface_transfer_multiprecision_modal( ...
        source, target, phys, options, 'quad_double');
    return;
end
[field, info] = drd_boc_closed_green.backends.mcode.quad_double.green_surface_transfer_expansion(source, target, phys, ...
    options, 4, 'quad_double', 'COMPLEX_QUAD_DOUBLE');
end

function value = algorithm(options)
value = 'direct';
if isfield(options, 'algorithm') && ~isempty(options.algorithm)
    value = lower(strtrim(char(options.algorithm)));
end
end
