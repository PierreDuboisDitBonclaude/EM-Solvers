function [field,info] = gaussian_source_fp64_scaled_native(source,target,phys,options)
%GAUSSIAN_SOURCE_FP64_SCALED_NATIVE Adapter to the active scaled native physics core.
if isnumeric(target), target=struct('xyz_m',target); end
options.backend='native_cpu';
[field,info]=drd_boc_closed_gaussian.core.gaussian_precision_compiled(source,target,phys,options,'fp64_scaled');
end
