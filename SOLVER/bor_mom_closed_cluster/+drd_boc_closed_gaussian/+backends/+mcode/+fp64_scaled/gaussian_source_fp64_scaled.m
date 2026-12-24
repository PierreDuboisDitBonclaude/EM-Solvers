function [field,info] = gaussian_source_fp64_scaled(source,target,phys,options)
%GAUSSIAN_SOURCE_FP64_SCALED Adapter to independent scaled M physics.
if nargin<4 || isempty(options), options=struct(); end
if isfield(options,'backend_function') && ~isempty(options.backend_function)
    [field,info]=options.backend_function(source,target,phys,options);
    return;
end
if isfield(options,'backend') && ~any(strcmp(options.backend,{'mcode_serial','serial_mcode','mcode','serial'}))
    error('gaussian_source:BackendUnavailable','This adapter requires a serial M backend or an explicit backend function.');
end
if isnumeric(target), target=struct('xyz_m',target); end
[field,info]=drd_boc_closed_gaussian.core.gaussian_precision_mcode_core(source,target,phys,options,'fp64_scaled');
end
