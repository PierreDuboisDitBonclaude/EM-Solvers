function [models, report] = imported_swe_quad_double(file_path, phys, options)
%IMPORTED_SWE_QUAD_DOUBLE Analyze sampled fields with scaled QD arithmetic.
[models, report] = drd_import.core.imported_swe_multiprecision( ...
    file_path, phys, options, 'quad_double');
end
