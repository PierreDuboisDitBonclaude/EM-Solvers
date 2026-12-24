function [result, info] = swe_field_mpfr(model, target, phys, options)
%SWE_FIELD_MPFR Scaled arbitrary-precision Hansen field evaluation.
[result, info] = drd_bor_closed_swe.core.swe_field_multiprecision( ...
    model, target, phys, options, 'mpfr');
end
