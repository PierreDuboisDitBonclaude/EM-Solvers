function [field,info]=gaussian_source_double_double(source,target,phys,options)
%GAUSSIAN_SOURCE_DOUBLE_DOUBLE Native two-limb Gaussian source.
[field,info]=drd_boc_closed_gaussian.core.gaussian_source_multiprecision(source,target,phys,options,'double_double');
end
