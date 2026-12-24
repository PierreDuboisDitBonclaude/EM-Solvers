function [model, info] = swe_from_currents_multiprecision( ...
        source, expansion, phys, options, precision)
%SWE_FROM_CURRENTS_MULTIPRECISION Preserve the public Hansen model API.
core_root = fileparts(mfilename('fullpath'));
root = fileparts(core_root);

if ~isfield(options, 'coefficient_backend_function') || ...
        isempty(options.coefficient_backend_function)
    error('swe_from_currents:MultiprecisionBackendMissing', ...
        'The selected precision requires its solver-local backend.');
end
options.precision = precision;
[model, info] = drd_swe_current.backends.mcode.fp64_compat.swe_from_currents_fp64_compat( ...
    source, expansion, phys, options);
info.precision = precision;
info.multiprecision_scope = ['ring Fourier sums, angular/radial ', ...
    'recurrences, modal products and Hansen coefficient sums'];
end
