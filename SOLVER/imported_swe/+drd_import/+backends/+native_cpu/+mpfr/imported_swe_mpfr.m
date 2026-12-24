function [models, report] = imported_swe_mpfr(file_path, phys, options)
%IMPORTED_SWE_MPFR Analyze sampled fields with arbitrary precision.
[models, report] = drd_import.core.imported_swe_multiprecision( ...
    file_path, phys, options, 'mpfr');
end
