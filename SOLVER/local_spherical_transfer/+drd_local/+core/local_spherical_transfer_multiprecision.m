function [field, model, info] = local_spherical_transfer_multiprecision( ...
        source, target, phys, options, precision)
%LOCAL_SPHERICAL_TRANSFER_MULTIPRECISION Preserve the public local API.
core_root = fileparts(mfilename('fullpath'));
root = fileparts(core_root);

backend = strtrim(char(option(options, 'backend', 'mcode_serial')));
if any(strcmpi(backend, {'serial_mcode', 'mcode_serial', 'mcode', 'serial'}))
    [field, model, info] = drd_local.core.local_spherical_transfer_expansion_core( ...
        source, target, phys, options, precision);
    return;
end
if ~isfield(options, 'backend_function') || isempty(options.backend_function)
    error('local_spherical_transfer:MultiprecisionBackendMissing', ...
        'The selected precision/backend implementation is unavailable.');
end
options.precision = precision;
[field, model, info] = drd_local.backends.mcode.fp64_compat.local_spherical_transfer_fp64_compat( ...
    source, target, phys, options);
info.precision = precision;
info.multiprecision_scope = ['source spectrum, outgoing and regular ', ...
    'radial recurrences, angular recurrences, local modal projection ', ...
    'and target-field synthesis'];
end

function value = option(input, name, fallback)
value = fallback;
if isstruct(input) && isfield(input, name) && ~isempty(input.(name))
    value = input.(name);
end
end
