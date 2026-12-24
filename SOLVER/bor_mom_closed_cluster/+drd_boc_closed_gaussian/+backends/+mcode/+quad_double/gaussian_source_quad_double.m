function [field,info]=gaussian_source_quad_double(source,target,phys,options)
%GAUSSIAN_SOURCE_QUAD_DOUBLE Native four-limb Gaussian source.
[field,info]=drd_boc_closed_gaussian.core.gaussian_source_multiprecision(source,target,phys,options,'quad_double');
end
