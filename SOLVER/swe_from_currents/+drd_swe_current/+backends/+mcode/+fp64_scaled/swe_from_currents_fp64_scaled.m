function [model, info] = swe_from_currents_fp64_scaled(source, expansion, phys, options)
%SWE_FROM_CURRENTS_FP64_SCALED Scaled Hansen projection with shared preparation.
[model, info] = drd_swe_current.core.swe_from_currents_multiprecision( ...
    source, expansion, phys, options, 'fp64_scaled');
end
