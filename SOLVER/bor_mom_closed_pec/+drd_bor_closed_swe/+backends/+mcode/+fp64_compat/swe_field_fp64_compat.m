function [result, info] = swe_field_fp64_compat(swe_model, target, phys, options)
%SWE_FIELD Evaluate an outgoing Hansen SWE without GUI dependencies.
%
% OPTIONS.operation selects one of:
%   near          finite-distance E and H at target.xyz_m or an N-by-3 array
%   surface       near field plus J=2*n cross H on target.normal_xyz
%   far_pattern   radius-independent field for target.direction_xyz
%   far_at_radius asymptotic field at target.observation_radius_m
%   far_grid      historical (2N+1)-by-(N+1) Gauss-Legendre pattern grid
%
% The serial M-code backend uses the original Hansen normalization,
% outgoing h_n^(1) radial functions and exp(+j*omega*t) public convention.

if nargin < 4 || isempty(options)
    options = struct();
end
selected_inputs=isfield(options,'precision_inputs');
if ~selected_inputs, validate_phys(phys); end
validate_model(swe_model);
if ~selected_inputs, check_frequency(swe_model,phys); end

if isfield(options, 'backend_function') && ~isempty(options.backend_function)
    if ~isa(options.backend_function, 'function_handle')
        error('swe_field:BackendFunction', ...
            'options.backend_function must be a function handle.');
    end
    [result, info] = options.backend_function( ...
        swe_model, target, phys, options);
    return;
end
backend = text_option(options, 'backend', 'serial_mcode');
has_point_backend = isfield(options, 'point_evaluator_function') && ...
    ~isempty(options.point_evaluator_function);
if ~strcmp(backend, 'serial_mcode') && ~has_point_backend
    error('swe_field:Backend', ...
        ['The isolated M-code solver supports backend=serial_mcode. ', ...
         'Pass a native backend through options.backend_function.']);
end

operation = infer_operation(target, options);
started = tic;
switch operation
    case 'near'
        xyz = target_xyz(target);
        [electric, magnetic, detail] = evaluate_near( ...
            swe_model, xyz, phys, options);
        [electric, magnetic] = select_fields(electric, magnetic, options);
        result = struct( ...
            'xyz_m', xyz, ...
            'E_Vpm', electric, ...
            'H_Apm', magnetic, ...
            'representation', 'full_finite_distance_field', ...
            'minimum_valid_radius_m', ...
                swe_model.minimum_valid_radius_m, ...
            'time_convention', 'exp(+j*omega*t)');
    case 'surface'
        [xyz, normal] = target_surface(target);
        [electric, magnetic, detail] = evaluate_near( ...
            swe_model, xyz, phys, options);
        current = 2*cross(normal, magnetic, 2);
        [electric, magnetic] = select_fields(electric, magnetic, options);
        result = struct( ...
            'xyz_m', xyz, ...
            'normal_xyz', normal, ...
            'E_Vpm', electric, ...
            'H_Apm', magnetic, ...
            'J_Apm', current, ...
            'representation', 'full_finite_distance_surface_field', ...
            'minimum_valid_radius_m', ...
                swe_model.minimum_valid_radius_m, ...
            'illumination_model', 'none_all_points_evaluated', ...
            'time_convention', 'exp(+j*omega*t)');
    case {'far_pattern', 'far_at_radius'}
        directions = target_directions(target);
        reference = reference_origin(options);
        [electric, magnetic, detail] = evaluate_far_pattern( ...
            swe_model, directions, phys, reference, options);
        if strcmp(operation, 'far_pattern')
            result = struct( ...
                'direction_xyz', directions, ...
                'E_radiation_V', electric, ...
                'H_radiation_A', magnetic, ...
                'representation', 'radiation_pattern', ...
                'reference_origin_xyz_m', reference, ...
                'time_convention', 'exp(+j*omega*t)');
        else
            radius = observation_radius(target, options);
            radial_factor = exp(-1i*phys.k*radius)/radius;
            result = struct( ...
                'direction_xyz', directions, ...
                'observation_radius_m', radius, ...
                'E_Vpm', electric*radial_factor, ...
                'H_Apm', magnetic*radial_factor, ...
                'representation', 'asymptotic_field_at_radius', ...
                'radial_factor', 'exp(-j*k*R)/R', ...
                'reference_origin_xyz_m', reference, ...
                'time_convention', 'exp(+j*omega*t)');
        end
    case 'far_grid'
        [directions, theta, phi, grid] = historical_far_grid( ...
            swe_model.order_N);
        if has_point_backend && ~strcmp(text_option(options,'precision','fp64_compat'),'fp64_compat')
            options.precision_generated_grid = grid;
        end
        reference = reference_origin(options);
        [electric, magnetic, detail] = evaluate_far_pattern( ...
            swe_model, directions, phys, reference, options);
        result = struct( ...
            'direction_xyz', directions, ...
            'E_radiation_V', electric, ...
            'H_radiation_A', magnetic, ...
            'theta_rad', theta, ...
            'phi_rad', phi, ...
            'grid', grid, ...
            'representation', 'hansen_radiation_pattern_grid', ...
            'reference_origin_xyz_m', reference, ...
            'time_convention', 'exp(+j*omega*t)');
    otherwise
        error('swe_field:Operation', 'Unknown operation: %s.', operation);
end

info = struct( ...
    'operation', operation, ...
    'algorithm', 'exact_hansen', ...
    'backend', backend, ...
    'precision', 'fp64', ...
    'coefficient_storage', coefficient_storage(swe_model.Q), ...
    'evaluation', detail, ...
    'elapsed_seconds', toc(started));
end

function [electric, magnetic, detail] = evaluate_near(model, xyz, phys, options)
options = precision_options(model, options);
rotation = double(model.rotation_local_to_global);
origin = reshape(double(model.translation_xyz_m), 1, 3);
center_local = reshape(double(model.plan.center_xyz_m), 1, 3);
options.precision_geometry = struct('xyz',xyz,'rotation',rotation, ...
    'origin',origin,'center',center_local,'farfield',false);
local = bsxfun(@minus, xyz, origin)*rotation;
relative = bsxfun(@minus, local, center_local);
radius = sqrt(sum(relative.^2, 2));
tolerance = 1e-11*max(1, model.minimum_valid_radius_m);
if ~isfield(options,'precision_inputs') && any(radius < model.minimum_valid_radius_m - tolerance)
    error('swe_field:Validity', ...
        'A target lies inside the outgoing-SWE validity sphere.');
end
if ~isfield(options,'precision_inputs') && any(radius <= 0)
    error('swe_field:Origin', ...
        'A target must not coincide with the expansion center.');
end

    theta = acos(max(-1, min(1, relative(:, 3)./radius)));
    phi = atan2(relative(:, 2), relative(:, 1));
    N = double(model.order_N);
    if is_sparse_coefficients(model.Q)
        if has_point_evaluator(options)
            [canonical_e, canonical_h, backend_detail] = ...
                synthesize_points(model.Q, N, radius, theta, phi, ...
                    phys, false, options);
        else
            [canonical_e, canonical_h, backend_detail] = ...
                synthesize_sparse_points(model.Q, N, radius, theta, phi, ...
                    phys, false);
        end
    else
        [Q, N] = dense_coefficients(model);
        [canonical_e, canonical_h, backend_detail] = synthesize_points( ...
            Q, N, radius, theta, phi, phys, false, options);
    end
electric = conj(canonical_e)*rotation.';
magnetic = conj(canonical_h)*rotation.';
detail = struct( ...
    'point_count', size(xyz, 1), ...
    'minimum_radius_m', min(radius), ...
    'maximum_radius_m', max(radius), ...
    'radial_family', 'outgoing_spherical_hankel_h1', ...
    'backend_detail', backend_detail);
end

function [electric, magnetic, detail] = evaluate_far_pattern( ...
        model, directions_global, phys, reference, options)
options = precision_options(model, options);
rotation = double(model.rotation_local_to_global);
raw_directions = directions_global;
if isfield(options,'precision_target') && isstruct(options.precision_target)
    if isfield(options.precision_target,'direction_xyz')
        raw_directions = options.precision_target.direction_xyz;
    end
end
options.precision_geometry = struct('xyz',raw_directions,'rotation',rotation, ...
    'origin',[0 0 0],'center',[0 0 0],'farfield',true);
directions_local = directions_global*rotation;
theta = acos(max(-1, min(1, directions_local(:, 3))));
phi = atan2(directions_local(:, 2), directions_local(:, 1));
    N = double(model.order_N);
    if is_sparse_coefficients(model.Q)
        if has_point_evaluator(options)
            [canonical_e, canonical_h, backend_detail] = ...
                synthesize_points(model.Q, N, ones(size(theta)), ...
                    theta, phi, phys, true, options);
        else
            [canonical_e, canonical_h, backend_detail] = ...
                synthesize_sparse_points(model.Q, N, ones(size(theta)), ...
                    theta, phi, phys, true);
        end
    else
        [Q, N] = dense_coefficients(model);
        [canonical_e, canonical_h, backend_detail] = synthesize_points( ...
            Q, N, ones(size(theta)), theta, phi, phys, true, options);
    end
normalization = sqrt(4*pi)*phys.k;
electric = conj(canonical_e/normalization)*rotation.';
magnetic = conj(canonical_h/normalization)*rotation.';

origin = reshape(double(model.translation_xyz_m), 1, 3);
center_local = reshape(double(model.plan.center_xyz_m), 1, 3);
center_global = origin + center_local*rotation.';
phase = exp(1i*phys.k*(directions_global*(center_global - reference).'));
electric = bsxfun(@times, electric, phase);
magnetic = bsxfun(@times, magnetic, phase);
detail = struct( ...
    'direction_count', size(directions_global, 1), ...
    'radial_family', 'hansen_farfield_limit', ...
    'normalization', '1/(sqrt(4*pi)*k)', ...
    'backend_detail', backend_detail);
end

function options = precision_options(model, options)
if isfield(model, 'Q_precision') && ~isempty(model.Q_precision)
    options.Q_precision = model.Q_precision;
end
end

function [electric, magnetic, backend_detail] = synthesize_points( ...
        Q, N, radius, theta, phi, phys, farfield, options)
point_count = numel(radius);

if isfield(options, 'point_evaluator_function') && ...
        ~isempty(options.point_evaluator_function)
    if ~isa(options.point_evaluator_function, 'function_handle')
        error('swe_field:PointEvaluatorFunction', ...
            'options.point_evaluator_function must be a function handle.');
    end
    % Compiled FP64 point kernels read a third dimension. Both hosts drop
    % trailing singleton axes. A zero degree-2 shell changes no field.
    if N==1 && isnumeric(Q) && isfield(options,'swe_point_backend')
        padded=complex(zeros(2,5,2));padded(:,2:4,1)=Q;
        Q=padded;N=2;
    end
    if is_sparse_coefficients(Q)
        alpha = [];
    else
        alpha = drd_bor_closed_swe.core.swe_field_alpha(N);
    end
    [electric, magnetic, backend_detail] = ...
        options.point_evaluator_function(Q, N, radius, theta, phi, ...
            phys, alpha, options);
    return;
end

if is_sparse_coefficients(Q)
    error('swe_field:SparseBackendRouting', ...
        ['Sparse-M coefficients require the internal sparse evaluator ', ...
         'or a sparse-aware point_evaluator_function.']);
end
electric_spherical = complex(zeros(point_count, 3));
magnetic_spherical = complex(zeros(point_count, 3));
Q1 = reshape(Q(1, :, :), 2*N + 1, N);
Q2 = reshape(Q(2, :, :), 2*N + 1, N);
alpha = drd_bor_closed_swe.core.swe_field_alpha(N);

for point = 1:point_count
    [P, D, V] = drd_bor_closed_swe.core.swe_field_angular_basis(N, theta(point));
    if farfield
        [radial, radial_two] = farfield_radial(N);
        beta_radial = zeros(1, N);
    else
        [radial, radial_two] = outgoing_radial(phys.k*radius(point), N);
        n = 1:N;
        beta_radial = n.*(n + 1).*radial/(phys.k*radius(point));
    end
    for m = -N:N
        row = m + N + 1;
        phase = exp(1i*m*phi(point));
        for n = max(1, abs(m)):N
            p = P(row, n, 1);
            d = D(row, n, 1);
            iv = 1i*V(row, n, 1);
            a = alpha(row, n);
            q1 = Q1(row, n);
            q2 = Q2(row, n);
            electric_spherical(point, 1) = ...
                electric_spherical(point, 1) + ...
                phase*a*beta_radial(n)*p*q2;
            electric_spherical(point, 2) = ...
                electric_spherical(point, 2) + ...
                phase*a*(radial(n)*iv*q1 + radial_two(n)*d*q2);
            electric_spherical(point, 3) = ...
                electric_spherical(point, 3) + ...
                phase*a*(-radial(n)*d*q1 + radial_two(n)*iv*q2);
            magnetic_spherical(point, 1) = ...
                magnetic_spherical(point, 1) + ...
                phase*a*beta_radial(n)*p*q1;
            magnetic_spherical(point, 2) = ...
                magnetic_spherical(point, 2) + ...
                phase*a*(radial(n)*iv*q2 + radial_two(n)*d*q1);
            magnetic_spherical(point, 3) = ...
                magnetic_spherical(point, 3) + ...
                phase*a*(-radial(n)*d*q2 + radial_two(n)*iv*q1);
        end
    end
end

electric_scale = phys.k/sqrt(phys.eta_0_admit);
magnetic_scale = -1i*phys.k*sqrt(phys.eta_0_admit);
electric_spherical = electric_spherical*electric_scale;
magnetic_spherical = magnetic_spherical*magnetic_scale;
electric = spherical_to_cartesian(electric_spherical, theta, phi);
magnetic = spherical_to_cartesian(magnetic_spherical, theta, phi);
backend_detail = struct('implementation', 'serial_mcode');
end

function [electric, magnetic, detail] = synthesize_sparse_points( ...
        modes, N, radius, theta, phi, phys, farfield)
point_count = numel(radius);
electric_spherical = complex(zeros(point_count, 3));
magnetic_spherical = complex(zeros(point_count, 3));
m_values = double(modes.m(:));
offsets = double(modes.offsets(:));
for point = 1:point_count
    [P, D, V] = drd_bor_closed_swe.core.high_order_associated_legendre( ...
        m_values, 1:N, theta(point));
    if farfield
        [radial, radial_two] = farfield_radial(N);
        beta_radial = zeros(1, N);
    else
        [radial, radial_two] = outgoing_radial(phys.k*radius(point), N);
        n_all = 1:N;
        beta_radial = n_all.*(n_all + 1).*radial/ ...
            (phys.k*radius(point));
    end
    for mode_index = 1:numel(m_values)
        m = m_values(mode_index);
        first_degree = double(modes.start_degree(mode_index));
        last_degree = double(modes.end_degree(mode_index));
        degrees = first_degree:last_degree;
        slots = offsets(mode_index) + (1:numel(degrees));
        phase = exp(1i*m*phi(point));
        for local_index = 1:numel(degrees)
            n = degrees(local_index);
            slot = slots(local_index);
            p = P(mode_index, n, 1);
            d = D(mode_index, n, 1);
            iv = 1i*V(mode_index, n, 1);
            q1 = modes.q1_scaled(slot);
            q2 = modes.q2_scaled(slot);
            electric_spherical(point, 1) = ...
                electric_spherical(point, 1) + ...
                phase*beta_radial(n)*p*q2;
            electric_spherical(point, 2) = ...
                electric_spherical(point, 2) + ...
                phase*(radial(n)*iv*q1 + radial_two(n)*d*q2);
            electric_spherical(point, 3) = ...
                electric_spherical(point, 3) + ...
                phase*(-radial(n)*d*q1 + radial_two(n)*iv*q2);
            magnetic_spherical(point, 1) = ...
                magnetic_spherical(point, 1) + ...
                phase*beta_radial(n)*p*q1;
            magnetic_spherical(point, 2) = ...
                magnetic_spherical(point, 2) + ...
                phase*(radial(n)*iv*q2 + radial_two(n)*d*q1);
            magnetic_spherical(point, 3) = ...
                magnetic_spherical(point, 3) + ...
                phase*(-radial(n)*d*q2 + radial_two(n)*iv*q1);
        end
    end
end
electric_spherical = electric_spherical* ...
    (phys.k/sqrt(phys.eta_0_admit));
magnetic_spherical = magnetic_spherical* ...
    (-1i*phys.k*sqrt(phys.eta_0_admit));
electric = spherical_to_cartesian(electric_spherical, theta, phi);
magnetic = spherical_to_cartesian(magnetic_spherical, theta, phi);
detail = struct('implementation', 'serial_sparse_m_high_order', ...
    'active_m_count', numel(m_values), ...
    'packed_degree_slots', double(modes.packed_degree_slots), ...
    'dense_expansion_avoided', true);
end

function cartesian = spherical_to_cartesian(spherical, theta, phi)
ct = cos(theta);
st = sin(theta);
cp = cos(phi);
sp = sin(phi);
radial = spherical(:, 1);
polar = spherical(:, 2);
azimuthal = spherical(:, 3);
cartesian = [ ...
    radial.*st.*cp + polar.*ct.*cp - azimuthal.*sp, ...
    radial.*st.*sp + polar.*ct.*sp + azimuthal.*cp, ...
    radial.*ct - polar.*st];
end

function [radial, radial_two] = outgoing_radial(argument, N)
if ~(isscalar(argument) && isreal(argument) && ...
        isfinite(argument) && argument > 0)
    error('swe_field:RadialArgument', ...
        'The outgoing radial argument k*r must be positive finite.');
end
[radial, radial_two] = drd_bor_closed_swe.core.high_order_spherical_radial( ...
    'h1', 1:N, argument);
if any(~isfinite(real(radial))) || any(~isfinite(imag(radial))) || ...
        any(~isfinite(real(radial_two))) || ...
        any(~isfinite(imag(radial_two)))
    error('swe_field:RadialRange', ...
        'Outgoing radial functions exceeded the FP64 range.');
end
end

function [radial, radial_two] = farfield_radial(N)
n = 1:N;
root_four_pi = sqrt(4*pi);
radial = root_four_pi*(-1i).^(n + 1);
radial_two = root_four_pi*(-1i).^n;
end

function [Q, N] = dense_coefficients(model)
N = double(model.order_N);
if ~isscalar(N) || ~isfinite(N) || N < 1 || N ~= round(N)
    error('swe_field:Model', 'The model order_N is invalid.');
end

if isnumeric(model.Q)
    Q = complex(double(model.Q));
    if ndims(Q)>3 || ~isequal([size(Q,1) size(Q,2) size(Q,3)], [2, 2*N + 1, N])
        error('swe_field:Model', ...
            'Dense Q must have size 2-by-(2N+1)-by-N.');
    end
elseif isstruct(model.Q) && isfield(model.Q, 'format') && ...
        strcmp(model.Q.format, 'SWE_SPARSE_M_FP64')
    Q = unpack_sparse_modes(model.Q, N);
else
    error('swe_field:Model', ...
        'Q must be dense or SWE_SPARSE_M_FP64 storage.');
end
if any(~isfinite(real(Q(:)))) || any(~isfinite(imag(Q(:))))
    error('swe_field:Model', 'Hansen coefficients must be finite.');
end
end

function result = is_sparse_coefficients(Q)
result = isstruct(Q) && isfield(Q, 'format') && ...
    strcmp(Q.format, 'SWE_SPARSE_M_FP64');
end

function result = has_point_evaluator(options)
result = isfield(options, 'point_evaluator_function') && ...
    ~isempty(options.point_evaluator_function);
end

function Q = unpack_sparse_modes(modes, N)
required = {'N', 'm', 'start_degree', 'end_degree', 'offsets', ...
    'q1_scaled', 'q2_scaled'};
if ~all(isfield(modes, required)) || double(modes.N) ~= N
    error('swe_field:SparseModel', ...
        'The sparse Hansen coefficient structure is incomplete.');
end
Q1 = complex(zeros(2*N + 1, N));
Q2 = complex(zeros(2*N + 1, N));
m_values = double(modes.m(:));
offsets = double(modes.offsets(:));
for index = 1:numel(m_values)
    first_degree = double(modes.start_degree(index));
    last_degree = double(modes.end_degree(index));
    degrees = first_degree:last_degree;
    slots = offsets(index) + (1:numel(degrees));
    alpha = 1./sqrt(2*pi*degrees.*(degrees + 1));
    if m_values(index) > 0
        alpha = alpha*((-1)^m_values(index));
    end
    row = m_values(index) + N + 1;
    Q1(row, degrees) = modes.q1_scaled(slots).'/alpha;
    Q2(row, degrees) = modes.q2_scaled(slots).'/alpha;
end
Q = complex(zeros(2, 2*N + 1, N));
Q(1, :, :) = reshape(Q1, 1, 2*N + 1, N);
Q(2, :, :) = reshape(Q2, 1, 2*N + 1, N);
end

function operation = infer_operation(target, options)
if isfield(options, 'operation') && ~isempty(options.operation)
    operation = lower(strtrim(char(options.operation)));
elseif isstruct(target) && isfield(target, 'normal_xyz')
    operation = 'surface';
elseif isstruct(target) && isfield(target, 'direction_xyz')
    operation = 'far_pattern';
else
    operation = 'near';
end
aliases = struct('field', 'near', 'currents', 'surface', ...
    'farfield', 'far_pattern');
if isfield(aliases, operation)
    operation = aliases.(operation);
end
end

function xyz = target_xyz(target)
if isstruct(target) && isfield(target, 'xyz_m')
    xyz = target.xyz_m;
else
    xyz = target;
end
xyz = double(xyz);
if isempty(xyz) || size(xyz, 2) ~= 3 || any(~isfinite(xyz(:)))
    error('swe_field:Target', 'Target points must be finite N-by-3 data.');
end
end

function [xyz, normal] = target_surface(target)
if ~isstruct(target) || ~isfield(target, 'xyz_m') || ...
        ~isfield(target, 'normal_xyz')
    error('swe_field:Surface', ...
        'target.xyz_m and target.normal_xyz are required.');
end
xyz = double(target.xyz_m);
normal = double(target.normal_xyz);
if isempty(xyz) || ~isequal(size(xyz), size(normal)) || ...
        size(xyz, 2) ~= 3 || any(~isfinite(xyz(:))) || ...
        any(~isfinite(normal(:)))
    error('swe_field:Surface', ...
        'Surface points and normals must be compatible finite N-by-3 arrays.');
end
end

function directions = target_directions(target)
if isstruct(target) && isfield(target, 'direction_xyz')
    directions = target.direction_xyz;
else
    directions = target;
end
directions = double(directions);
lengths = sqrt(sum(directions.^2, 2));
if isempty(directions) || size(directions, 2) ~= 3 || ...
        any(~isfinite(directions(:))) || any(lengths <= 0)
    error('swe_field:Directions', ...
        'Directions must be finite nonzero N-by-3 rows.');
end
directions = bsxfun(@rdivide, directions, lengths);
end

function radius = observation_radius(target, options)
radius = [];
if isstruct(target) && isfield(target, 'observation_radius_m')
    radius = target.observation_radius_m;
elseif isfield(options, 'observation_radius_m')
    radius = options.observation_radius_m;
end
if isempty(radius)
    radius = 1;
end
radius = double(radius);
if ~isscalar(radius) || ~isreal(radius) || ~isfinite(radius) || radius <= 0
    error('swe_field:Radius', ...
        'observation_radius_m must be a positive finite scalar.');
end
end

function reference = reference_origin(options)
reference = [0, 0, 0];
if isfield(options, 'reference_origin_xyz_m') && ...
        ~isempty(options.reference_origin_xyz_m)
    reference = reshape(double(options.reference_origin_xyz_m), 1, 3);
end
if any(~isfinite(reference))
    error('swe_field:Reference', ...
        'reference_origin_xyz_m must contain three finite coordinates.');
end
end

function [electric, magnetic] = select_fields(electric, magnetic, options)
calculate_electric = logical_option(options, 'calculate_electric', true);
calculate_magnetic = logical_option(options, 'calculate_magnetic', true);
if ~calculate_electric && ~calculate_magnetic
    error('swe_field:Options', 'At least E or H must be requested.');
end
if ~calculate_electric
    electric = [];
end
if ~calculate_magnetic
    magnetic = [];
end
end

function [directions, theta_values, phi_values, grid] = ...
        historical_far_grid(N)
[mu, weights] = drd_bor_closed_swe.core.high_order_gauss_legendre(N + 1, -1, 1);
theta = acos(mu(:));
phi = (0:2*N).'*2*pi/(2*N + 1);
[PHI, THETA] = ndgrid(phi, theta);
directions = [ ...
    sin(THETA(:)).*cos(PHI(:)), ...
    sin(THETA(:)).*sin(PHI(:)), ...
    cos(THETA(:))];
theta_values = THETA(:);
phi_values = PHI(:);
grid = struct( ...
    'N', N, ...
    'M', 2*N + 1, ...
    'MN0', N + 1, ...
    'ts', N + 1, ...
    'ps', 2*N + 1, ...
    'name', 'gl', ...
    'mu', mu, ...
    'wmu', weights, ...
    'theta', theta, ...
    'phi', phi, ...
    'mu_grid', cos(THETA), ...
    'phi_grid', PHI, ...
    'theta_grid', THETA, ...
    'dphi', 2*pi/(2*N + 1));
end

function validate_model(model)
required = {'format_id', 'plan', 'Q', 'order_N', 'center_xyz_m', ...
    'minimum_valid_radius_m', 'rotation_local_to_global', ...
    'translation_xyz_m'};
if ~isstruct(model) || ~isscalar(model) || ...
        ~all(isfield(model, required)) || ...
        ~strcmp(model.format_id, 'drd_standalone_hansen_swe')
    error('swe_field:Model', 'Invalid standalone Hansen SWE model.');
end
rotation = double(model.rotation_local_to_global);
if ~isequal(size(rotation), [3, 3]) || any(~isfinite(rotation(:))) || ...
        norm(rotation.'*rotation - eye(3), 'fro') > 1e-8 || ...
        det(rotation) < 0
    error('swe_field:Model', 'Model rotation is invalid.');
end
if ~isstruct(model.plan) || ~isfield(model.plan, 'phys') || ...
        ~isfield(model.plan, 'center_xyz_m') || ...
        ~isscalar(model.minimum_valid_radius_m) || ...
        ~isfinite(model.minimum_valid_radius_m) || ...
        model.minimum_valid_radius_m < 0
    error('swe_field:Model', 'Model plan or validity radius is invalid.');
end
end

function validate_phys(phys)
if ~isstruct(phys) || ~isscalar(phys)
    error('swe_field:Physics', 'phys must be a scalar struct.');
end
required = {'f', 'k', 'mu_0', 'eps_0', 'eta_0_imp', ...
    'eta_0_admit', 'lambda', 'c'};
for index = 1:numel(required)
    name = required{index};
    if ~isfield(phys, name) || ~isnumeric(phys.(name)) || ...
            ~isscalar(phys.(name)) || ~isreal(phys.(name)) || ...
            ~isfinite(phys.(name)) || phys.(name) <= 0
        error('swe_field:Physics', ...
            'phys.%s must be positive finite real.', name);
    end
end
expected_k = 2*pi*phys.f/phys.c;
if abs(phys.k - expected_k)/max(abs(expected_k), realmin) > 1e-10
    error('swe_field:Physics', ...
        'phys.k is inconsistent with phys.f and phys.c.');
end
end

function check_frequency(model, phys)
model_frequency = double(model.plan.phys.f);
if abs(model_frequency - phys.f)/max(model_frequency, phys.f) > 1e-10
    error('swe_field:Frequency', 'SWE model and phys frequencies differ.');
end
end

function storage = coefficient_storage(Q)
if isstruct(Q)
    storage = 'sparse_m';
else
    storage = 'dense';
end
end

function value = text_option(options, name, default_value)
value = default_value;
if isfield(options, name) && ~isempty(options.(name))
    value = options.(name);
end
value = lower(strtrim(char(value)));
end

function value = logical_option(options, name, default_value)
value = default_value;
if isfield(options, name) && ~isempty(options.(name))
    value = options.(name);
end
if ~(isscalar(value) && (islogical(value) || isnumeric(value)))
    error('swe_field:Option', ...
        'options.%s must be a logical scalar.', name);
end
value = logical(value);
end
