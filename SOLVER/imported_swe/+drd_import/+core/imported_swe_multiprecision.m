function [models, report] = imported_swe_multiprecision( ...
        file_path, phys, options, precision)
%IMPORTED_SWE_MULTIPRECISION Preserve every public import mode and parser.
core_root = fileparts(mfilename('fullpath'));
root = fileparts(core_root);

if ~isfield(options, 'precision_backend_function') || ...
        isempty(options.precision_backend_function)
    error('imported_swe:MultiprecisionBackendMissing', ...
        'The selected precision/backend implementation is unavailable.');
end
options.precision = precision;
[models, report] = drd_import.backends.mcode.fp64_compat.imported_swe_fp64_compat(file_path, phys, options);
for index = 1:numel(models)
    if isfield(models(index), 'analysis')
        models(index).analysis.precision = precision;
        models(index).analysis.multiprecision_scope = ...
            ['phi spectrum, angular/radial recurrences, quadrature, ', ...
             'modal products and Hansen coefficient inversion'];
    end
end
report.precision = precision;
end
