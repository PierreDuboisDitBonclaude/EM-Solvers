function [electric, magnetic, info] = swe_prepared_cuda_points( ...
        Q, N, radius, theta, phi, phys, unused_alpha, options)
%SWE_PREPARED_CUDA_POINTS Evaluate a prepared finite-distance SWE on CUDA.

state = require_state(options, N);
activate_native_path();
root = fileparts(mfilename('fullpath'));
radius = double(radius(:)); theta = double(theta(:)); phi = double(phi(:));
switch state.kind
    case 'sparse_m'
        modes = state.payload;
        library = drd_bor_closed_swe.resource_path(root, 'native', 'bin', ...
            'swe_cuda_sparse_m_backend.dll');
        [Er, Et, Ep, Hr, Ht, Hp, status, timing] = ...
            drd_bor_closed_swe.native('call', 'backends/cuda/fp64_compat/swe_prepared_cuda/swe_prepared_cuda_points.m', 'swe_cuda_sparse_m_points_mex', library, double(N), ...
                double(modes.m), double(modes.offsets), ...
                modes.q1_scaled, modes.q2_scaled, ...
                modes.recurrence_a, modes.recurrence_b, ...
                radius, theta, phi, phys.k);
    case 'horizontal_band'
        modes = state.payload;
        if any(abs(sin(theta)) < 32*eps)
            error('swe_prepared_cuda:HorizontalPole', ...
                'horizontal_band excludes exact polar targets.');
        end
        point_group = double(option(options, 'point_group', ...
            1 + (numel(radius) >= 2000)));
        library = drd_bor_closed_swe.resource_path(root, 'native', 'bin', ...
            'swe_cuda_horizontal_band_optimized_backend.dll');
        [Er, Et, Ep, Hr, Ht, Hp, status, timing] = ...
            drd_bor_closed_swe.native('call', 'backends/cuda/fp64_compat/swe_prepared_cuda/swe_prepared_cuda_points.m', 'swe_cuda_horizontal_band_optimized_points_mex', library, ...
                double(N), double(modes.maximum_m), ...
                modes.q1_positive, modes.q2_positive, ...
                modes.q1_negative, modes.q2_negative, ...
                modes.log2_diagonal, modes.recurrence_c, ...
                modes.recurrence_d, modes.derivative_b, ...
                modes.vertical_a_m, modes.vertical_b_m, ...
                modes.vertical_a_upper, modes.vertical_b_upper, ...
                radius, theta, phi, phys.k, point_group);
    case 'catalog'
        data = state.payload;
        variant_id = catalog_variant_id(state.variant);
        library = drd_bor_closed_swe.resource_path(root, 'native', 'bin', ...
            'swe_cuda_catalog_backend.dll');
        catalog = data.catalog;
        [Er, Et, Ep, Hr, Ht, Hp, status, timing] = ...
            drd_bor_closed_swe.native('call', 'backends/cuda/fp64_compat/swe_prepared_cuda/swe_prepared_cuda_points.m', 'swe_cuda_catalog_points_mex', library, data.Q, radius, theta, ...
                phi, phys.k, data.alpha, catalog.maximum_N, ...
                catalog.recurrence_a, catalog.recurrence_b, ...
                catalog.diagonal_factor, catalog.next_degree_factor, ...
                variant_id);
    otherwise
        error('swe_prepared_cuda:State', 'Unknown prepared state kind.');
end
if any(status ~= 0)
    error('swe_prepared_cuda:RadialRange', ...
        '%d CUDA points exceeded the FP64 radial range.', sum(status ~= 0));
end
Er = Er*(phys.k/sqrt(phys.eta_0_admit));
Et = Et*(phys.k/sqrt(phys.eta_0_admit));
Ep = Ep*(phys.k/sqrt(phys.eta_0_admit));
Hr = Hr*(-1i*phys.k*sqrt(phys.eta_0_admit));
Ht = Ht*(-1i*phys.k*sqrt(phys.eta_0_admit));
Hp = Hp*(-1i*phys.k*sqrt(phys.eta_0_admit));
electric = spherical_to_cartesian([Er, Et, Ep], theta, phi);
magnetic = spherical_to_cartesian([Hr, Ht, Hp], theta, phi);
info = struct('implementation', 'prepared_cuda', ...
    'variant', state.variant, 'kind', state.kind, ...
    'input_coefficient_storage', coefficient_storage(Q), ...
    'status', status, 'native_timing', timing, ...
    'prepared_seconds', state.prepared_seconds);
end

function storage = coefficient_storage(Q)
if isstruct(Q) && isfield(Q, 'storage') && ~isempty(Q.storage)
    storage = lower(strtrim(char(Q.storage)));
elseif isstruct(Q) && isfield(Q, 'format') && ...
        strcmp(Q.format, 'SWE_SPARSE_M_FP64')
    storage = 'sparse_m';
elseif isnumeric(Q) && ~isempty(Q)
    storage = 'dense';
else
    storage = 'not_supplied';
end
end

function state = require_state(options, N)
if ~isstruct(options) || ~isfield(options, 'prepared_state')
    error('swe_prepared_cuda:State', ...
        'options.prepared_state is required.');
end
state = options.prepared_state;
if ~isstruct(state) || ~isfield(state, 'format_id') || ...
        ~strcmp(state.format_id, 'drd_swe_prepared_cuda') || state.N ~= N
    error('swe_prepared_cuda:State', ...
        'The prepared state is invalid or has a different order N.');
end
end

function activate_native_path()
persistent activated_dir
root = fileparts(mfilename('fullpath'));
if exist('OCTAVE_VERSION', 'builtin') ~= 0
    runtime = 'octave';
else
    runtime = 'matlab';
end
path_value = drd_bor_closed_swe.resource_path(root, 'native', 'bin', runtime);
if isempty(activated_dir) || ~strcmp(activated_dir, path_value) || ...
        drd_bor_closed_swe.native('exists', 'backends/cuda/fp64_compat/swe_prepared_cuda/swe_prepared_cuda_points.m', 'swe_cuda_sparse_m_points_mex', 'file') ~= 3

    activated_dir = path_value;
end
end

function id = catalog_variant_id(variant)
names = {'catalog_base', 'catalog_invariants', ...
    'catalog_radial_precomputed', 'catalog_coefficient_prepared', ...
    'catalog_coefficient_reuse'};
id = find(strcmp(variant, names), 1) - 1;
if isempty(id), error('swe_prepared_cuda:Variant', 'Invalid catalog variant.'); end
end

function xyz = spherical_to_cartesian(spherical, theta, phi)
ct = cos(theta); st = sin(theta); cp = cos(phi); sp = sin(phi);
xyz = [spherical(:, 1).*st.*cp + spherical(:, 2).*ct.*cp - ...
        spherical(:, 3).*sp, ...
    spherical(:, 1).*st.*sp + spherical(:, 2).*ct.*sp + ...
        spherical(:, 3).*cp, ...
    spherical(:, 1).*ct - spherical(:, 2).*st];
end

function value = option(options, name, fallback)
value = fallback;
if isstruct(options) && isfield(options, name) && ~isempty(options.(name))
    value = options.(name);
end
end
