function [result, info] = swe_field_double_double(model, target, phys, options)
%SWE_FIELD_DOUBLE_DOUBLE Scaled two-limb Hansen field evaluation.
[result, info] = drd_boc_closed_swe.core.swe_field_multiprecision( ...
    model, target, phys, options, 'double_double');
end
