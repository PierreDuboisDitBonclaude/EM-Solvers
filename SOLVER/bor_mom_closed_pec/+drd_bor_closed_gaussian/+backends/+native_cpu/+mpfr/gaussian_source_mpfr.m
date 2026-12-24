function [field,info]=gaussian_source_mpfr(source,target,phys,options)
%GAUSSIAN_SOURCE_MPFR Arbitrary-precision Gaussian source.
[field,info]=drd_bor_closed_gaussian.core.gaussian_source_multiprecision(source,target,phys,options,'mpfr');
end
