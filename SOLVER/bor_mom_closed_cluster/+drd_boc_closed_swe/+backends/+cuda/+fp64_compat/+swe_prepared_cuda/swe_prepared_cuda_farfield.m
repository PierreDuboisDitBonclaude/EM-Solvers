function [result, info] = swe_prepared_cuda_farfield( ...
        model, target, phys, options)
%SWE_PREPARED_CUDA_FARFIELD Exact sparse-M Hansen far field on CUDA.

if ~isstruct(options) || ~isfield(options, 'prepared_state')
    error('swe_prepared_cuda:State', 'options.prepared_state is required.');
end
state = options.prepared_state;
if ~isstruct(state) || ~isfield(state, 'format_id') || ...
        ~strcmp(state.format_id, 'drd_swe_prepared_cuda') || ...
        ~strcmp(state.kind, 'sparse_m') || state.N ~= model.order_N
    error('swe_prepared_cuda:State', ...
        'Sparse-M prepared state matching model.order_N is required.');
end
operation = lower(strtrim(char(option(options, 'operation', 'far_pattern'))));
if ~any(strcmp(operation, {'far_pattern', 'far_at_radius'}))
    error('swe_prepared_cuda:Operation', ...
        'Prepared sparse-M farfield supports far_pattern or far_at_radius.');
end
directions = double(target.direction_xyz);
lengths = sqrt(sum(directions.^2, 2));
directions = bsxfun(@rdivide, directions, lengths);
rotation = double(model.rotation_local_to_global);
directions_local = directions*rotation;
theta = acos(max(-1, min(1, directions_local(:, 3))));
phi = atan2(directions_local(:, 2), directions_local(:, 1));
activate_native_path();
root = fileparts(mfilename('fullpath'));
library = drd_boc_closed_swe.resource_path(root, 'native', 'bin', ...
    'swe_cuda_sparse_m_backend.dll');
modes = state.payload;
[K_theta, K_phi, timing] = drd_boc_closed_swe.native('call', 'backends/cuda/fp64_compat/swe_prepared_cuda/swe_prepared_cuda_farfield.m', 'swe_cuda_sparse_m_farfield_mex',  ...
    library, double(state.N), double(modes.m), double(modes.offsets), ...
    modes.q1_scaled, modes.q2_scaled, modes.recurrence_a, ...
    modes.recurrence_b, theta, phi);
K_theta = K_theta*(phys.k*sqrt(1/phys.eta_0_admit));
K_phi = K_phi*(phys.k*sqrt(1/phys.eta_0_admit));
canonical_local = spherical_transverse_to_cartesian( ...
    K_theta, K_phi, theta, phi);
normalization = sqrt(4*pi)*phys.k;
electric = conj(canonical_local/normalization)*rotation.';
reference = reshape(double(option(options, ...
    'reference_origin_xyz_m', [0, 0, 0])), 1, 3);
origin = reshape(double(model.translation_xyz_m), 1, 3);
center_local = reshape(double(model.plan.center_xyz_m), 1, 3);
center_global = origin + center_local*rotation.';
phase = exp(1i*phys.k*(directions*(center_global - reference).'));
electric = bsxfun(@times, electric, phase);
magnetic = cross(directions, electric, 2)/phys.eta_0_imp;
if strcmp(operation, 'far_pattern')
    result = struct('direction_xyz', directions, ...
        'E_radiation_V', electric, 'H_radiation_A', magnetic, ...
        'representation', 'radiation_pattern', ...
        'reference_origin_xyz_m', reference, ...
        'time_convention', 'exp(+j*omega*t)');
else
    radius = double(target.observation_radius_m);
    radial_factor = exp(-1i*phys.k*radius)/radius;
    result = struct('direction_xyz', directions, ...
        'observation_radius_m', radius, ...
        'E_Vpm', electric*radial_factor, ...
        'H_Apm', magnetic*radial_factor, ...
        'representation', 'asymptotic_field_at_radius', ...
        'radial_factor', 'exp(-j*k*R)/R', ...
        'reference_origin_xyz_m', reference, ...
        'time_convention', 'exp(+j*omega*t)');
end
info = struct('operation', operation, ...
    'algorithm', 'exact_hansen_sparse_m', ...
    'backend', 'prepared_cuda', 'precision', 'fp64', ...
    'coefficient_storage', 'sparse_m', 'native_timing', timing, ...
    'prepared_seconds', state.prepared_seconds);
end

function xyz = spherical_transverse_to_cartesian(theta_field, phi_field, ...
        theta, phi)
ct = cos(theta); st = sin(theta); cp = cos(phi); sp = sin(phi);
xyz = [theta_field.*ct.*cp - phi_field.*sp, ...
    theta_field.*ct.*sp + phi_field.*cp, -theta_field.*st];
end

function activate_native_path()
persistent activated_dir
root = fileparts(mfilename('fullpath'));
if exist('OCTAVE_VERSION', 'builtin') ~= 0
    runtime = 'octave';
else
    runtime = 'matlab';
end
path_value = drd_boc_closed_swe.resource_path(root, 'native', 'bin', runtime);
if isempty(activated_dir) || ~strcmp(activated_dir, path_value) || ...
        drd_boc_closed_swe.native('exists', 'backends/cuda/fp64_compat/swe_prepared_cuda/swe_prepared_cuda_farfield.m', 'swe_cuda_sparse_m_farfield_mex', 'file') ~= 3

    activated_dir = path_value;
end
end

function value = option(options, name, fallback)
value = fallback;
if isstruct(options) && isfield(options, name) && ~isempty(options.(name))
    value = options.(name);
end
end
