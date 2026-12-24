function [E, detail] = farfield_from_currents_cuda( ...
        xyz, current, weight, direction, phys, radius, options)
%FARFIELD_FROM_CURRENTS_CUDA Double-Precision direct CUDA backend.

weighted_current = bsxfun(@times, complex(double(current)), double(weight(:)));
factor = -1i .* (2 .* pi .* double(phys.f)) .* double(phys.mu_0) .* ...
    exp(-1i .* double(phys.k) .* double(radius)) ./ ...
    (4 .* pi .* double(radius));
if exist('OCTAVE_VERSION', 'builtin') ~= 0
    [E, timing] = drd_boc_closed_green.backends.cuda.fp64_compat.po_cuda.POFarFieldCUDAOctave( ...
        double(direction), double(xyz), weighted_current, ...
        double(phys.k), factor);
else
    variant = backend_text(options, 'cuda_kernel_variant', 'tiled');
    threads = backend_number(options, 'cuda_thread_count', 128);
    [E, timing] = drd_boc_closed_green.backends.cuda.fp64_compat.po_cuda.POFarFieldCUDAMATLAB( ...
        double(direction), double(xyz), weighted_current, ...
        double(phys.k), factor, variant, threads);
end
detail = timing;
detail.implementation = 'cuda_direct';
end

function value = backend_text(options, name, fallback)
value = char(backend_value(options, name, fallback));
end

function value = backend_number(options, name, fallback)
value = round(double(backend_value(options, name, fallback)));
end

function value = backend_value(options, name, fallback)
value = fallback;
if isstruct(options) && isfield(options, name) && ~isempty(options.(name))
    value = options.(name);
end
end
