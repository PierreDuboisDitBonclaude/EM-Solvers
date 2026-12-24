function [result, info] = swe_field_mpfr(model, target, phys, options)
%SWE_FIELD_MPFR Scaled arbitrary-precision Hansen field evaluation.
[result, info] = drd_swe_field.core.swe_field_multiprecision( ...
    model, target, phys, options, 'mpfr');
end
