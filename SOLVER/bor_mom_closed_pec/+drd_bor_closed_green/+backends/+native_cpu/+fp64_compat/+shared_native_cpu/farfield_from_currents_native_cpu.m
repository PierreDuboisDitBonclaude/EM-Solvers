function [E, detail] = farfield_from_currents_native_cpu( ...
        xyz, current, weight, direction, phys, radius, options)
%FARFIELD_FROM_CURRENTS_NATIVE_CPU Native CPU/OpenMP direct backend.

% Use as options.backend_function for farfield_from_currents.

thread_count = backend_thread_count(options);
weighted_current = bsxfun(@times, complex(double(current)), double(weight(:)));
factor = -1i .* (2 .* pi .* double(phys.f)) .* double(phys.mu_0) .* ...
    exp(-1i .* double(phys.k) .* double(radius)) ./ ...
    (4 .* pi .* double(radius));
E = drd_bor_closed_green.backends.native_cpu.fp64_compat.shared_native_cpu.native_cpu_call('farfield', double(direction), double(xyz), ...
    weighted_current, double(phys.k), factor, thread_count);
detail = struct('implementation', 'native_cpu', ...
    'thread_count', thread_count, 'precision', 'fp64');
end

function count = backend_thread_count(options)
count = round(double(backend_option(options, 'worker_count', 1)));
if ~isscalar(count) || ~isfinite(count) || count < 1
    error('farfield_from_currents_native_cpu:Threads', ...
        'options.worker_count must be a positive integer.');
end
end

function value = backend_option(options, name, fallback)
value = fallback;
if isstruct(options) && isfield(options, name) && ~isempty(options.(name))
    value = options.(name);
end
end
