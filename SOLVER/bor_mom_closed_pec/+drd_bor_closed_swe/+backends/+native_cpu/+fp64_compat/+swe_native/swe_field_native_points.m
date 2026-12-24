function [electric, magnetic, detail] = swe_field_native_points( ...
        Q, N, radius, theta, phi, phys, alpha, options)
%SWE_FIELD_NATIVE_POINTS Native CPU/OpenMP/CUDA finite-radius evaluator.

[Q, alpha] = dense_coefficients(Q, N, alpha);
drd_bor_closed_swe.backends.native_cpu.fp64_compat.swe_native.swe_native_activate();
backend = lower(strtrim(char(backend_value( ...
    options, 'swe_point_backend', 'native_cpu'))));
operation = lower(strtrim(char(backend_value(options, 'operation', 'near'))));
farfield = any(strcmp(operation, ...
    {'far', 'far_pattern', 'far_at_radius', 'far_grid'}));
if strcmp(backend, 'native_cpu_serial')
    [Er, Et, Ep, Hr, Ht, Hp, status] = ...
        drd_bor_closed_swe.native('call', 'backends/native_cpu/fp64_compat/swe_native/swe_field_native_points.m', 'swe_evaluate_points_serial_mex', Q, radius, theta, phi, ...
            double(phys.k), alpha, farfield);
    timing = [];
elseif strcmp(backend, 'native_cpu') || strcmp(backend, 'openmp_cpu')
    [Er, Et, Ep, Hr, Ht, Hp, status] = ...
        drd_bor_closed_swe.native('call', 'backends/native_cpu/fp64_compat/swe_native/swe_field_native_points.m', 'swe_evaluate_points_mex', Q, radius, theta, phi, ...
            double(phys.k), alpha, farfield);
    timing = [];
elseif strcmp(backend, 'cuda')
    root = fileparts(mfilename('fullpath'));
    library = drd_bor_closed_swe.resource_path(root, 'bin', 'swe_cuda_backend.dll');
    [Er, Et, Ep, Hr, Ht, Hp, status, timing] = ...
        drd_bor_closed_swe.native('call', 'backends/native_cpu/fp64_compat/swe_native/swe_field_native_points.m', 'swe_cuda_points_mex', library, Q, radius, theta, phi, ...
            double(phys.k), alpha, farfield);
else
    error('swe_field_native_points:Backend', ...
        'Unknown swe_point_backend %s.', backend);
end

if any(status ~= 0)
    error('swe_field_native_points:RadialRange', ...
        '%d point(s) exceeded the native FP64 radial range.', ...
        sum(status ~= 0));
end
electric_scale = phys.k/sqrt(phys.eta_0_admit);
magnetic_scale = -1i*phys.k*sqrt(phys.eta_0_admit);
electric = spherical_to_cartesian( ...
    [Er, Et, Ep].*electric_scale, theta, phi);
magnetic = spherical_to_cartesian( ...
    [Hr, Ht, Hp].*magnetic_scale, theta, phi);
detail = struct('implementation', backend, ...
    'point_count', numel(radius), 'status', status, ...
    'timings_ms', timing);
end

function cartesian = spherical_to_cartesian(spherical, theta, phi)
ct = cos(theta); st = sin(theta); cp = cos(phi); sp = sin(phi);
radial = spherical(:, 1); polar = spherical(:, 2);
azimuthal = spherical(:, 3);
cartesian = [ ...
    radial.*st.*cp + polar.*ct.*cp - azimuthal.*sp, ...
    radial.*st.*sp + polar.*ct.*sp + azimuthal.*cp, ...
    radial.*ct - polar.*st];
end

function result = backend_value(options, name, fallback)
result = fallback;
if isstruct(options) && isfield(options, name) && ~isempty(options.(name))
    result = options.(name);
end
end

function [Q, alpha] = dense_coefficients(Q, N, alpha)
if isnumeric(Q), Q = complex(double(Q)); return; end
required = {'N', 'm', 'start_degree', 'end_degree', 'offsets', ...
    'q1_scaled', 'q2_scaled'};
if ~isstruct(Q) || ~all(isfield(Q, required)) || double(Q.N) ~= N
    error('swe_field_native_points:SparseModel', ...
        'The sparse Hansen coefficient structure is incomplete.');
end
alpha = drd_bor_closed_swe.core.swe_field_alpha(N);
Q = unpack_sparse(Q, N, alpha);
end

function Q = unpack_sparse(input, N, alpha)
Q1 = complex(zeros(2*N + 1, N));
Q2 = complex(zeros(2*N + 1, N));
for index = 1:numel(input.m)
    m = double(input.m(index));
    degrees = double(input.start_degree(index)):double(input.end_degree(index));
    slots = double(input.offsets(index)) + (1:numel(degrees));
    row = m + N + 1;
    Q1(row, degrees) = input.q1_scaled(slots).' ./ alpha(row, degrees);
    Q2(row, degrees) = input.q2_scaled(slots).' ./ alpha(row, degrees);
end
Q = complex(zeros(2, 2*N + 1, N));
Q(1, :, :) = reshape(Q1, 1, 2*N + 1, N);
Q(2, :, :) = reshape(Q2, 1, 2*N + 1, N);
end
