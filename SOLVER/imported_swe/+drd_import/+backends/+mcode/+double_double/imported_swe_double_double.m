function [models, report] = imported_swe_double_double(file_path, phys, options)
%IMPORTED_SWE_DOUBLE_DOUBLE Analyze sampled fields with scaled DD arithmetic.
[models, report] = drd_import.core.imported_swe_multiprecision( ...
    file_path, phys, options, 'double_double');
end
