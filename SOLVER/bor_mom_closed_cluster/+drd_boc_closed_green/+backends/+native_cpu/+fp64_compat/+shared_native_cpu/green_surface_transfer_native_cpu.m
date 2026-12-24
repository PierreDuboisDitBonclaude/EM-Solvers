function [E, H, detail] = green_surface_transfer_native_cpu( ...
        source, target, phys, options)
%GREEN_SURFACE_TRANSFER_NATIVE_CPU Native CPU/OpenMP Green backend.

% Use as options.backend_function for green_surface_transfer.

algorithm = strtrim(char(backend_option(options, 'algorithm', 'direct')));
if ~strcmpi(algorithm, 'direct')
    error('green_surface_transfer_native_cpu:Algorithm', ...
        'The backend evaluates the direct pairwise Green kernel only.');
end
[E, H, detail] = native_pairwise(double(target.xyz_m), ...
    double(source.xyz_m), complex(double(source.J_Apm)), ...
    double(source.dS_m2(:)), phys, options);
end

function [E, H, detail] = native_pairwise( ...
        observation, source, current, weight, phys, options)
thread_count = backend_thread_count(options);
calculate_E = logical(backend_option(options, 'calculate_electric', false));
calculate_H = logical(backend_option(options, 'calculate_magnetic', true));
[E, H] = drd_boc_closed_green.backends.native_cpu.fp64_compat.shared_native_cpu.native_cpu_call('green', double(observation), ...
    double(source), complex(double(current)), double(weight(:)), ...
    double(phys.k), double(phys.f), double(phys.mu_0), ...
    calculate_E, thread_count);
if ~calculate_E, E = []; end
if ~calculate_H, H = []; end
detail = struct('implementation', 'native_cpu_pairwise', ...
    'thread_count', thread_count, 'precision', 'fp64', ...
    'calculate_electric', calculate_E, ...
    'calculate_magnetic', calculate_H);
detail.observed_openmp_threads=drd_boc_closed_green.backends.native_cpu.fp64_compat.shared_native_cpu.native_cpu_call('observed_openmp_threads');
end

function count = backend_thread_count(options)
count = round(double(backend_option(options, 'worker_count', 1)));
if ~isscalar(count) || ~isfinite(count) || count < 1
    error('green_surface_transfer_native_cpu:Threads', ...
        'options.worker_count must be a positive integer.');
end
end

function value = backend_option(options, name, fallback)
value = fallback;
if isstruct(options) && isfield(options, name) && ~isempty(options.(name))
    value = options.(name);
end
end
