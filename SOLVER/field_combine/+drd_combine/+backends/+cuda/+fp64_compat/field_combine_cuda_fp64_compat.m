function [result, info] = field_combine_cuda_fp64_compat( ...
        field_stack, coefficients, phys, options)
%FIELD_COMBINE_CUDA_FP64_COMPAT CUDA established coherent sum.
if nargin < 3, phys = struct(); end %#ok<NASGU>
if nargin < 4 || isempty(options), options = struct(); end
[result, info] = drd_combine.core.field_combine_cuda_dispatch( ...
    field_stack, coefficients, options, 'fp64_compat');
end
