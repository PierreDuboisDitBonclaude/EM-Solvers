function [result, info] = swe_field_quad_double(model, target, phys, options)
%SWE_FIELD_QUAD_DOUBLE Scaled four-limb Hansen field evaluation.
[result, info] = drd_boc_closed_swe.core.swe_field_multiprecision( ...
    model, target, phys, options, 'quad_double');
end
