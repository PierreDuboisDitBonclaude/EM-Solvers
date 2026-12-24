function [E_total, H_total, execution] = solve( ...
        source_public, target_public, phys, options)
%SOLVE Axisymmetric modal Green transfer between ring grids.
%
%   Each retained azimuthal mode is evaluated on one observation meridian.
%   Rotational covariance reconstructs that mode on every azimuth point.
%   The operator is matrix-free and keeps the established direct Green path
%   completely separate.

    if nargin < 4 || isempty(options)
        options = struct();
    end
    if ~isfield(options, 'axis_origin') && ...
            isfield(source_public, 'axis_origin_xyz_m')
        options.axis_origin = source_public.axis_origin_xyz_m;
    end
    if ~isfield(options, 'axis_rotation') && ...
            isfield(source_public, 'axis_rotation_local_to_global')
        options.axis_rotation = source_public.axis_rotation_local_to_global;
    end
    source_surface = public_surface(source_public, 'source');
    observation_surface = public_surface(target_public, 'target');
    if ~isfield(source_public, 'J_Apm')
        error('green_surface_transfer:ModalSource', ...
            'source.J_Apm is required by modal_ring.');
    end
    source_current = source_public.J_Apm;
    options = normalize_options(options);
    source = describe_surface(source_surface, options, 'source');
    observation = describe_surface( ...
        observation_surface, options, 'observation');
    source_current = validate_current(source_current, source.point_count);

    current_local = source_current * options.axis_rotation;
    current_cylindrical = cartesian_to_cylindrical( ...
        current_local, source.phi);
    [coefficients, modal_diagnostics] = modal_coefficients( ...
        source, current_cylindrical, options);
    m_values = modal_diagnostics.selected_m;
    if isfield(options,'operation') && strcmp(options.operation,'mode_spectrum')
        E_total=[];H_total=[];
        execution=struct('mode_spectrum',struct('m_values',modal_diagnostics.available_m, ...
            'energy',modal_diagnostics.energy_by_m(:),'meaning','area_weighted_current_spectrum'));
        return;
    end
    kernel_source = kernel_quadrature(source, options);

    if options.calculate_electric
        E_modal = complex(zeros(observation.ring_count, 3, numel(m_values)));
    else
        E_modal = [];
    end
    if options.calculate_magnetic
        H_modal = complex(zeros(observation.ring_count, 3, numel(m_values)));
    else
        H_modal = [];
    end
    green_execution = cell(numel(m_values), 1);
    total_timer = tic;
    representative_points = observation.x_global( ...
        observation.first_index, :);

    reuse=field_or_default(options,'reuse_operator',false);
    if reuse
        [E_modal,H_modal,operator]=drd_green.core.green_modal_ring.reusable( ...
            kernel_source,observation,phys,options,m_values,coefficients);
    else
    for mode_index = 1:numel(m_values)
        m = m_values(mode_index);
        mode_current_cylindrical = coefficients( ...
            kernel_source.radial_index, :, mode_index) .* ...
            exp(1i .* m .* kernel_source.phi);
        mode_current_local = cylindrical_to_cartesian( ...
            mode_current_cylindrical, kernel_source.phi);
        mode_current_global = mode_current_local * ...
            options.axis_rotation.';
        green_options = struct('algorithm', 'direct', ...
            'backend', options.backend, ...
            'block_memory_mb', options.block_memory_mb, ...
            'calculate_electric', options.calculate_electric, ...
            'calculate_magnetic', options.calculate_magnetic, ...
            'calculate_current', false);
        green_options = copy_backend_options(options, green_options);
        if isempty(options.pairwise_backend_function)
            [E_representative, H_representative, ...
                green_execution{mode_index}] = ...
                drd_green.core.green_modal_ring_legacy.solve(representative_points, ...
                kernel_source.x_global, mode_current_global, ...
                kernel_source.integration_weight, phys, green_options);
        else
            pair_source = struct('xyz_m', kernel_source.x_global, ...
                'J_Apm', mode_current_global, ...
                'dS_m2', kernel_source.integration_weight);
            pair_target = struct('xyz_m', representative_points);
            [E_representative, H_representative, ...
                green_execution{mode_index}] = ...
                options.pairwise_backend_function( ...
                pair_source, pair_target, phys, green_options);
        end
        phase_to_zero = exp(-1i .* m .* observation.first_phi);
        if options.calculate_magnetic
            H_local = H_representative * options.axis_rotation;
            H_modal(:, :, mode_index) = cartesian_to_cylindrical( ...
                H_local, observation.first_phi) .* phase_to_zero;
        end
        if options.calculate_electric
            E_local = E_representative * options.axis_rotation;
            E_modal(:, :, mode_index) = cartesian_to_cylindrical( ...
                E_local, observation.first_phi) .* phase_to_zero;
        end
    end

    end
    if options.calculate_magnetic
        H_local = reconstruct_modes(H_modal, m_values, observation);
        H_total = cylindrical_to_cartesian(H_local, observation.phi) * ...
            options.axis_rotation.';
    else
        H_total = [];
    end
    if options.calculate_electric
        E_local = reconstruct_modes(E_modal, m_values, observation);
        E_total = cylindrical_to_cartesian(E_local, observation.phi) * ...
            options.axis_rotation.';
    else
        E_total = [];
    end

    elapsed_seconds = toc(total_timer);
    direct_interactions = double(kernel_source.point_count) .* ...
        double(observation.point_count);
    modal_interactions = double(kernel_source.point_count) .* ...
        double(observation.ring_count) .* double(numel(m_values));
    execution = struct('method', 'matrix_free_modal_ring_green', ...
        'schema_version', 1, 'selected_m', m_values, ...
        'modal_diagnostics', modal_diagnostics, ...
        'source', summary(source), 'observation', summary(observation), ...
        'kernel_source', summary(kernel_source), ...
        'green', {green_execution}, 'elapsed_seconds', elapsed_seconds, ...
        'direct_interaction_count', direct_interactions, ...
        'modal_interaction_count', modal_interactions, ...
        'nominal_interaction_reduction', direct_interactions ./ ...
            max(modal_interactions, 1), ...
        'calculate_electric', options.calculate_electric, ...
        'calculate_magnetic', options.calculate_magnetic, ...
        'backend', options.backend, 'precision', 'double');
    if reuse
        execution.method='reusable_modal_ring_green';execution.operator=operator;
        execution.green={};execution.modal_interaction_count=[];
        execution.nominal_interaction_reduction=[];
    end
end

function options = normalize_options(options)
    options.axis_origin = reshape(double(field_or_default( ...
        options, 'axis_origin', [0, 0, 0])), 1, 3);
    options.axis_rotation = double(field_or_default( ...
        options, 'axis_rotation', eye(3)));
    options.m_values = double(field_or_default(options, 'm_values', []));
    options.mode_relative_energy_tolerance = double(field_or_default( ...
        options, 'mode_relative_energy_tolerance', 1e-12));
    options.calculate_electric = logical(field_or_default( ...
        options, 'calculate_electric', false));
    options.calculate_magnetic = logical(field_or_default( ...
        options, 'calculate_magnetic', true));
    options.pairwise_backend_function = field_or_default( ...
        options, 'pairwise_backend_function', []);
    options.backend = char(field_or_default(options, 'backend', 'cpu'));
    options.block_memory_mb = double(field_or_default( ...
        options, 'block_memory_mb', 512));
    options.geometry_tolerance = double(field_or_default( ...
        options, 'geometry_tolerance', 1e-9));
    options.kernel_phi_count = field_or_default( ...
        options, 'kernel_phi_count', []);
    if ~options.calculate_electric && ~options.calculate_magnetic && ...
            ~strcmp(field_or_default(options,'operation','field'),'mode_spectrum')
        error('At least one of E or H must be requested.');
    end
    if ~isempty(options.pairwise_backend_function) && ...
            ~isa(options.pairwise_backend_function, 'function_handle')
        error('pairwise_backend_function must be a function handle.');
    end
    if ~isequal(size(options.axis_rotation), [3, 3]) || ...
            norm(options.axis_rotation.' * options.axis_rotation - eye(3), ...
            'fro') > 1e-10 || det(options.axis_rotation) < 0
        error('axis_rotation must be a proper orthonormal 3x3 matrix.');
    end
    if any(~isfinite(options.axis_origin)) || ...
            ~isscalar(options.mode_relative_energy_tolerance) || ...
            options.mode_relative_energy_tolerance < 0 || ...
            options.mode_relative_energy_tolerance >= 1
        error('Invalid modal-ring coordinate or mode tolerance option.');
    end
    if ~isempty(options.m_values) && ...
            (any(~isfinite(options.m_values)) || ...
            any(options.m_values ~= round(options.m_values)))
        error('m_values must contain integer azimuthal orders.');
    end
    options.m_values = unique(options.m_values(:).', 'stable');
end

function target = copy_backend_options(source, target)
names = {'worker_count', 'cuda_kernel_variant', ...
    'cuda_observation_block_size', 'ocl_pair_memory_mb'};
for index = 1:numel(names)
    if isfield(source, names{index})
        target.(names{index}) = source.(names{index});
    end
end
end

function kernel = kernel_quadrature(source, options)
    requested = options.kernel_phi_count;
    if isempty(requested)
        kernel = source;
        return;
    end
    requested = double(requested(:));
    if isscalar(requested)
        requested = repmat(requested, source.ring_count, 1);
    end
    if numel(requested) ~= source.ring_count || ...
            any(~isfinite(requested)) || any(requested < 3) || ...
            any(requested ~= round(requested))
        error(['kernel_phi_count must be one integer >= 3 or one ', ...
            'such integer per source ring.']);
    end
    total_count = sum(requested);
    radial_index = zeros(total_count, 1);
    phi = zeros(total_count, 1);
    x_local = zeros(total_count, 3);
    integration_weight = zeros(total_count, 1);
    cursor = 1;
    for ring = 1:source.ring_count
        count = requested(ring);
        rows = cursor:(cursor + count - 1);
        ring_phi = (0:(count - 1)).' .* (2 .* pi ./ count);
        radial_index(rows) = ring;
        phi(rows) = ring_phi;
        x_local(rows, :) = [source.ring_rho(ring) .* cos(ring_phi), ...
            source.ring_rho(ring) .* sin(ring_phi), ...
            repmat(source.ring_z(ring), count, 1)];
        integration_weight(rows) = source.ring_weight(ring) ./ count;
        cursor = cursor + count;
    end
    x_global = bsxfun(@plus, ...
        x_local * options.axis_rotation.', options.axis_origin);
    first_index = cumsum([1; requested(1:end - 1)]);
    kernel = struct('x_global', x_global, 'x_local', x_local, ...
        'integration_weight', integration_weight, ...
        'radial_index', radial_index, 'rho', hypot( ...
            x_local(:, 1), x_local(:, 2)), 'phi', phi, ...
        'ring_count', source.ring_count, 'point_count', total_count, ...
        'points_per_ring', requested, 'first_index', first_index, ...
        'first_phi', zeros(source.ring_count, 1), ...
        'ring_rho', source.ring_rho, 'ring_z', source.ring_z, ...
        'ring_weight', source.ring_weight);
end

function surface = describe_surface(input, options, name)
    required = {'x_global', 'integration_weight', 'radial_index'};
    for index = 1:numel(required)
        if ~isfield(input, required{index})
            error('%s surface requires %s.', name, required{index});
        end
    end
    x_global = double(input.x_global);
    if size(x_global, 2) ~= 3 || isempty(x_global)
        error('%s x_global must be a nonempty Nx3 array.', name);
    end
    radial_index = double(input.radial_index(:));
    weight = double(input.integration_weight(:));
    if numel(radial_index) ~= size(x_global, 1) || ...
            numel(weight) ~= size(x_global, 1) || ...
            any(radial_index < 1) || any(radial_index ~= round(radial_index))
        error('%s surface arrays have incompatible lengths.', name);
    end
    ring_count = max(radial_index);
    if ~isequal(unique(radial_index).', 1:ring_count)
        error('%s radial_index must enumerate contiguous rings.', name);
    end
    x_local = bsxfun(@minus, x_global, options.axis_origin) * ...
        options.axis_rotation;
    rho = hypot(x_local(:, 1), x_local(:, 2));
    phi = atan2(x_local(:, 2), x_local(:, 1));
    phi(phi < 0) = phi(phi < 0) + 2 .* pi;
    first_index = zeros(ring_count, 1);
    first_phi = zeros(ring_count, 1);
    point_count = zeros(ring_count, 1);
    ring_rho = zeros(ring_count, 1);
    ring_z = zeros(ring_count, 1);
    ring_weight = zeros(ring_count, 1);
    tolerance = options.geometry_tolerance .* ...
        max(1, max(abs(x_local(:))));
    for ring = 1:ring_count
        rows = find(radial_index == ring);
        [ring_phi, order] = sort(phi(rows));
        rows = rows(order);
        first_index(ring) = rows(1);
        first_phi(ring) = ring_phi(1);
        point_count(ring) = numel(rows);
        ring_rho(ring) = mean(rho(rows));
        ring_z(ring) = mean(x_local(rows, 3));
        ring_weight(ring) = sum(weight(rows));
        rho_deviation = abs(rho(rows) - mean(rho(rows)));
        z_deviation = abs(x_local(rows, 3) - mean(x_local(rows, 3)));
        if any(rho_deviation(:) > tolerance) || ...
                any(z_deviation(:) > tolerance)
            error('%s ring %d is not axisymmetric.', name, ring);
        end
        expected = ring_phi(1) + ...
            (0:(numel(rows) - 1)).' .* (2 .* pi ./ numel(rows));
        wrapped_error = angle(exp(1i .* (ring_phi - expected)));
        if max(abs(wrapped_error)) > 1e-10
            error('%s ring %d is not uniformly sampled in phi.', name, ring);
        end
        weight_deviation = abs(weight(rows) - mean(weight(rows)));
        weight_scale = max(abs(weight(rows)));
        if any(weight_deviation(:) > 1e-10 * max(1, weight_scale))
            error('%s ring %d does not have constant azimuth weights.', ...
                name, ring);
        end
    end
    surface = struct('x_global', x_global, 'x_local', x_local, ...
        'integration_weight', weight, 'radial_index', radial_index, ...
        'rho', rho, 'phi', phi, 'ring_count', ring_count, ...
        'point_count', size(x_global, 1), ...
        'points_per_ring', point_count, 'first_index', first_index, ...
        'first_phi', first_phi, 'ring_rho', ring_rho, ...
        'ring_z', ring_z, 'ring_weight', ring_weight);
end

function current = validate_current(current, count)
    current = double(current);
    if size(current, 2) ~= 3 || size(current, 1) ~= count || ...
            any(~isfinite(current(:)))
        error('source_current must be a finite source_count-by-3 array.');
    end
end

function [coefficients, diagnostics] = modal_coefficients( ...
        surface, current, options)
    minimum_count = min(surface.points_per_ring);
    if mod(minimum_count, 2) == 0
        available_m = (-minimum_count / 2):(minimum_count / 2 - 1);
    else
        half = floor(minimum_count ./ 2);
        available_m = -half:half;
    end
    if ~isempty(options.m_values)
        assert(all(ismember(options.m_values,available_m)),'Mode exceeds Nyquist range.');
        available_m=options.m_values(:).';
    end
    all_coefficients = complex(zeros( ...
        surface.ring_count, 3, numel(available_m)));
    energy = zeros(size(available_m));
    ring_weight = accumarray(surface.radial_index, ...
        surface.integration_weight, [surface.ring_count, 1], @sum);
    [~,order]=sort(surface.radial_index);
    first=1;
    for ring = 1:surface.ring_count
        n=surface.points_per_ring(ring);
        rows=order(first:first+n-1);first=first+n;
        % Bound the temporary Fourier phase array, including in full mode.
        width=max(1,floor(2^20/n));
        values=complex(zeros(numel(available_m),3));
        for j=1:width:numel(available_m)
            ids=j:min(j+width-1,numel(available_m));
            phase=exp(-1i .* surface.phi(rows)*available_m(ids));
            values(ids,:)=(phase.' * current(rows,:))/n;
        end
        all_coefficients(ring, :, :) = permute(values, [3, 2, 1]);
        energy = energy + ring_weight(ring) .* sum(abs(values) .^ 2, 2).';
    end
    total_energy = sum(energy);
    if isempty(options.m_values)
        if total_energy <= realmin
            selected = available_m(1);
        else
            selected = available_m(energy >= ...
                options.mode_relative_energy_tolerance .* max(energy));
        end
    else
        selected = options.m_values;
        if any(~ismember(selected, available_m))
            error(['Requested m_values exceed the common Nyquist range ', ...
                '[%d,%d].'], available_m(1), available_m(end));
        end
    end
    [~,selected_indices]=ismember(selected,available_m);
    coefficients = all_coefficients(:, :, selected_indices);
    retained_energy = sum(energy(selected_indices));
    diagnostics = struct('available_m', available_m, ...
        'energy_by_m', energy, 'selected_m', selected, ...
        'total_energy', total_energy, 'retained_energy', retained_energy, ...
        'retained_fraction', retained_energy ./ max(total_energy, realmin), ...
        'selection_tolerance', options.mode_relative_energy_tolerance);
    diagnostics.energy_scope='common_band';
    if numel(available_m)<minimum_count
        diagnostics.energy_scope='requested_modes_only';
        diagnostics.total_energy=NaN;
        diagnostics.retained_fraction=NaN;
    end
end

function cylindrical = cartesian_to_cylindrical(cartesian, phi)
    c = cos(phi(:));
    s = sin(phi(:));
    cylindrical = [cartesian(:, 1) .* c + cartesian(:, 2) .* s, ...
        -cartesian(:, 1) .* s + cartesian(:, 2) .* c, cartesian(:, 3)];
end

function cartesian = cylindrical_to_cartesian(cylindrical, phi)
    c = cos(phi(:));
    s = sin(phi(:));
    cartesian = [cylindrical(:, 1) .* c - cylindrical(:, 2) .* s, ...
        cylindrical(:, 1) .* s + cylindrical(:, 2) .* c, ...
        cylindrical(:, 3)];
end

function values = reconstruct_modes(modal, m_values, observation)
    values = complex(zeros(observation.point_count, 3));
    for mode_index = 1:numel(m_values)
        phase = exp(1i .* m_values(mode_index) .* observation.phi);
        values = values + modal(observation.radial_index, :, mode_index) .* ...
            phase;
    end
end

function data = summary(surface)
    data = struct('point_count', surface.point_count, ...
        'ring_count', surface.ring_count, ...
        'minimum_points_per_ring', min(surface.points_per_ring), ...
        'maximum_points_per_ring', max(surface.points_per_ring));
end

function value = field_or_default(data, name, default_value)
    if isfield(data, name)
        value = data.(name);
    else
        value = default_value;
    end
end

function surface = public_surface(data, name)
    required = {'xyz_m', 'dS_m2', 'ring_id'};
    if ~isstruct(data) || ~all(isfield(data, required))
        error('green_surface_transfer:ModalSurface', ...
            '%s requires xyz_m, dS_m2 and ring_id.', name);
    end
    surface = struct('x_global', data.xyz_m, ...
        'integration_weight', data.dS_m2, ...
        'radial_index', data.ring_id);
end
