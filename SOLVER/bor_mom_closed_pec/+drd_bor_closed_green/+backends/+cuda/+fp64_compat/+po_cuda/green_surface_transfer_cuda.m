function [E, H, detail] = green_surface_transfer_cuda( ...
        source, target, phys, options)
%GREEN_SURFACE_TRANSFER_CUDA Native CUDA direct pairwise Green backend.

algorithm = strtrim(char(backend_value(options, 'algorithm', 'direct')));
if ~strcmpi(algorithm, 'direct')
    error('green_surface_transfer_cuda:Algorithm', ...
        'The backend evaluates the direct pairwise Green kernel only.');
end
[E, H, detail] = cuda_pairwise(double(target.xyz_m), ...
    double(source.xyz_m), complex(double(source.J_Apm)), ...
    double(source.dS_m2(:)), phys, options);
end

function [E, H, detail] = cuda_pairwise( ...
        observation, source, current, weight, phys, options)
calculate_E = logical(backend_value(options, 'calculate_electric', false));
calculate_H = logical(backend_value(options, 'calculate_magnetic', true));
block_size = round(double(backend_value( ...
    options, 'cuda_observation_block_size', 160000)));
variant = char(backend_value(options, 'cuda_kernel_variant', 'direct'));
if exist('OCTAVE_VERSION', 'builtin') ~= 0
    [E, H, timing, plan] = drd_bor_closed_green.backends.cuda.fp64_compat.po_cuda.POGreenCUDABlockedOctave( ...
        observation, source, current, weight, phys, block_size, variant, ...
        calculate_E, calculate_H);
else
    [E, H, timing, plan] = drd_bor_closed_green.backends.cuda.fp64_compat.po_cuda.POGreenCUDABlockedMATLAB( ...
        observation, source, current, weight, phys, block_size, variant, ...
        calculate_E, calculate_H);
end
detail = timing;
detail.implementation = 'cuda_pairwise';
detail.plan = plan;
end

function value = backend_value(options, name, fallback)
value = fallback;
if isstruct(options) && isfield(options, name) && ~isempty(options.(name))
    value = options.(name);
end
end
