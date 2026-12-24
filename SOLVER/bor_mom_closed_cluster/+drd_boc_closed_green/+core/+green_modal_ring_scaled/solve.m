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

    current_scaled = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('from_double', source_current);
    if isfield(source_public, 'J_mantissa_exponent') && ...
            ~isempty(source_public.J_mantissa_exponent)
        p = source_public.J_mantissa_exponent;
        if ~isstruct(p) || ~all(isfield(p, {'mantissa','exponent2'})) || ...
                ~isequal(size(p.mantissa), size(source_current)) || ...
                ~isequal(size(p.exponent2), size(source_current))
            error('green_surface_transfer:SourcePrecision', 'Invalid scaled modal current.');
        end
        current_scaled = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('from_parts', p.mantissa, p.exponent2);
    end
    current_local = rotate_scaled(current_scaled, options.axis_rotation);
    current_cylindrical = cartesian_to_cylindrical_scaled( ...
        current_local, source.phi);
    [coefficients, modal_diagnostics] = modal_coefficients_scaled( ...
        source, current_cylindrical, options);
    m_values = modal_diagnostics.selected_m;
    kernel_source = kernel_quadrature(source, options);

    if options.calculate_electric
        E_modal = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('zero', ...
            [observation.ring_count, 3, numel(m_values)]);
    else
        E_modal = [];
    end
    if options.calculate_magnetic
        H_modal = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('zero', ...
            [observation.ring_count, 3, numel(m_values)]);
    else
        H_modal = [];
    end
    green_execution = cell(numel(m_values), 1);
    total_timer = tic;
    representative_points = observation.x_global( ...
        observation.first_index, :);

    for mode_index = 1:numel(m_values)
        m = m_values(mode_index);
        mode_current_cylindrical = modal_current( ...
            coefficients, kernel_source.radial_index, mode_index, ...
            exp(1i .* m .* kernel_source.phi));
        mode_current_local = cylindrical_to_cartesian_scaled( ...
            mode_current_cylindrical, kernel_source.phi);
        mode_current_global = rotate_scaled( ...
            mode_current_local, options.axis_rotation.');
        green_options = struct('algorithm', 'direct', ...
            'backend', options.backend, ...
            'precision', 'fp64_scaled', ...
            'block_memory_mb', options.block_memory_mb, ...
            'calculate_electric', options.calculate_electric, ...
            'calculate_magnetic', options.calculate_magnetic, ...
            'calculate_current', false, 'return_scaled_output', true);
        green_options = copy_backend_options(options, green_options);
        if isempty(options.pairwise_backend_function)
            [~, ~, green_execution{mode_index}] = drd_boc_closed_green.backends.mcode.fp64_scaled.green_direct_scaled( ...
                kernel_source.x_global, mode_current_global, ...
                kernel_source.integration_weight, representative_points, ...
                phys, options.calculate_electric, green_options);
        else
            pair_source = struct('xyz_m', kernel_source.x_global, ...
                'J_Apm', drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('to_double', mode_current_global), ...
                'J_mantissa_exponent', mode_current_global, ...
                'dS_m2', kernel_source.integration_weight);
            pair_target = struct('xyz_m', representative_points);
            [pair_field, pair_info] = options.pairwise_backend_function( ...
                pair_source, pair_target, phys, green_options);
            if ~isfield(pair_field, 'E_mantissa_exponent') && ...
                    options.calculate_electric
                error('green_surface_transfer:ScaledBackendOutput', ...
                    'Scaled pairwise backend did not return precise E.');
            end
            if ~isfield(pair_field, 'H_mantissa_exponent') && ...
                    options.calculate_magnetic
                error('green_surface_transfer:ScaledBackendOutput', ...
                    'Scaled pairwise backend did not return precise H.');
            end
            scaled_output = struct( ...
                'E', drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('zero', size(representative_points)), ...
                'H', drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('zero', size(representative_points)));
            if options.calculate_electric
                scaled_output.E = pair_field.E_mantissa_exponent;
            end
            if options.calculate_magnetic
                scaled_output.H = pair_field.H_mantissa_exponent;
            end
            green_execution{mode_index} = pair_info;
            green_execution{mode_index}.scaled_output = scaled_output;
        end
        phase_to_zero = exp(-1i .* m .* observation.first_phi);
        if options.calculate_magnetic
            H_local = rotate_scaled( ...
                green_execution{mode_index}.scaled_output.H, ...
                options.axis_rotation);
            H_value = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', ...
                cartesian_to_cylindrical_scaled( ...
                    H_local, observation.first_phi), ...
                    repmat(phase_to_zero, 1, 3));
            H_modal = set_mode(H_modal, mode_index, H_value);
        end
        if options.calculate_electric
            E_local = rotate_scaled( ...
                green_execution{mode_index}.scaled_output.E, ...
                options.axis_rotation);
            E_value = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', ...
                cartesian_to_cylindrical_scaled( ...
                    E_local, observation.first_phi), ...
                    repmat(phase_to_zero, 1, 3));
            E_modal = set_mode(E_modal, mode_index, E_value);
        end
    end

    if options.calculate_magnetic
        H_local = reconstruct_modes_scaled(H_modal, m_values, observation);
        H_scaled = rotate_scaled(cylindrical_to_cartesian_scaled( ...
            H_local, observation.phi), options.axis_rotation.');
        H_total = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('to_double', H_scaled);
    else
        H_total = [];
        H_scaled = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('zero', [observation.point_count, 3]);
    end
    if options.calculate_electric
        E_local = reconstruct_modes_scaled(E_modal, m_values, observation);
        E_scaled = rotate_scaled(cylindrical_to_cartesian_scaled( ...
            E_local, observation.phi), options.axis_rotation.');
        E_total = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('to_double', E_scaled);
    else
        E_total = [];
        E_scaled = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('zero', [observation.point_count, 3]);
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
        'backend', options.backend, 'precision', 'fp64_scaled', ...
        'mantissa_exponent_propagated', true, ...
        'scaled_output', struct('E', E_scaled, 'H', H_scaled));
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
    if ~options.calculate_electric && ~options.calculate_magnetic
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
        if max(weight_deviation(:)) > 1e-10 * max(1, weight_scale(:))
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

function [coefficients, diagnostics] = modal_coefficients_scaled( ...
        surface, current, options)
    minimum_count = min(surface.points_per_ring);
    if mod(minimum_count, 2) == 0
        available_m = (-minimum_count / 2):(minimum_count / 2 - 1);
    else
        half = floor(minimum_count ./ 2);
        available_m = -half:half;
    end
    all_coefficients = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('zero', ...
        [surface.ring_count, 3, numel(available_m)]);
    energy = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('zero', [1, numel(available_m)]);
    ring_weight = accumarray(surface.radial_index, ...
        surface.integration_weight, [surface.ring_count, 1], @sum);
    for ring = 1:surface.ring_count
        rows = find(surface.radial_index == ring);
        phase = exp(-1i .* surface.phi(rows) * available_m);
        for mode_index = 1:numel(available_m)
            for component_index = 1:3
                samples = indexed_component(current, rows, component_index);
                value = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('sum', drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', ...
                    samples, phase(:, mode_index)), 1);
                value = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', value, 1 ./ numel(rows));
                all_coefficients = set_coefficient(all_coefficients, ...
                    ring, component_index, mode_index, value);
            end
        end
    end
    for mode_index = 1:numel(available_m)
        values = mode_slice(all_coefficients, mode_index);
        terms = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('from_parts', abs(values.mantissa).^2, ...
            2 .* values.exponent2);
        terms = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', terms, repmat(ring_weight, 1, 3));
        mode_energy = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('sum', terms, 1);
        mode_energy = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('sum', mode_energy, 2);
        energy = set_vector_value(energy, mode_index, mode_energy);
    end
    total_energy_scaled = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('sum', energy, 2);
    if total_energy_scaled.mantissa == 0
        relative_energy = zeros(size(available_m));
    else
        relative_energy = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('to_double', ...
            drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('divide', energy, total_energy_scaled));
    end
    total_energy = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('to_double', total_energy_scaled);
    if isempty(options.m_values)
        if total_energy_scaled.mantissa == 0
            selected = available_m(1);
        else
            selected = available_m(relative_energy >= ...
                options.mode_relative_energy_tolerance .* ...
                max(relative_energy));
        end
    else
        selected = options.m_values;
        if any(~ismember(selected, available_m))
            error(['Requested m_values exceed the common Nyquist range ', ...
                '[%d,%d].'], available_m(1), available_m(end));
        end
    end
    selected_indices = arrayfun(@(m) find(available_m == m, 1), selected);
    coefficients = selected_modes(all_coefficients, selected_indices);
    retained_fraction = sum(relative_energy(selected_indices));
    retained_energy = retained_fraction .* total_energy;
    diagnostics = struct('available_m', available_m, ...
        'energy_by_m', relative_energy, ...
        'energy_by_m_normalization', 'fraction_of_total', ...
        'energy_scaled', energy, 'selected_m', selected, ...
        'total_energy', total_energy, 'retained_energy', retained_energy, ...
        'retained_fraction', retained_fraction, ...
        'selection_tolerance', options.mode_relative_energy_tolerance);
end

function cylindrical = cartesian_to_cylindrical_scaled(cartesian, phi)
    c = cos(phi(:));
    s = sin(phi(:));
    cylindrical = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('zero', [numel(c), 3]);
    x = indexed_component(cartesian, ':', 1);
    y = indexed_component(cartesian, ':', 2);
    z = indexed_component(cartesian, ':', 3);
    cylindrical = set_column(cylindrical, 1, drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('add', ...
        drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', x, c), drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', y, s)));
    cylindrical = set_column(cylindrical, 2, drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('add', ...
        drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', x, -s), drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', y, c)));
    cylindrical = set_column(cylindrical, 3, z);
end

function cartesian = cylindrical_to_cartesian_scaled(cylindrical, phi)
    c = cos(phi(:));
    s = sin(phi(:));
    cartesian = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('zero', [numel(c), 3]);
    rho = indexed_component(cylindrical, ':', 1);
    azimuth = indexed_component(cylindrical, ':', 2);
    axial = indexed_component(cylindrical, ':', 3);
    cartesian = set_column(cartesian, 1, drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('add', ...
        drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', rho, c), ...
        drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', azimuth, -s)));
    cartesian = set_column(cartesian, 2, drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('add', ...
        drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', rho, s), ...
        drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', azimuth, c)));
    cartesian = set_column(cartesian, 3, axial);
end

function values = reconstruct_modes_scaled(modal, m_values, observation)
    values = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('zero', [observation.point_count, 3]);
    for mode_index = 1:numel(m_values)
        phase = exp(1i .* m_values(mode_index) .* observation.phi);
        mode = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('from_parts', ...
            modal.mantissa(observation.radial_index, :, mode_index), ...
            modal.exponent2(observation.radial_index, :, mode_index));
        values = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('add', values, ...
            drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', mode, repmat(phase, 1, 3)));
    end
end

function current = modal_current(coefficients, radial_index, ...
        mode_index, phase)
current = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('from_parts', ...
    coefficients.mantissa(radial_index, :, mode_index), ...
    coefficients.exponent2(radial_index, :, mode_index));
current = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', current, repmat(phase, 1, 3));
end

function output = rotate_scaled(input, rotation)
output = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('zero', [size(input.mantissa, 1), 3]);
for column = 1:3
    value = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('zero', [size(input.mantissa, 1), 1]);
    for source_column = 1:3
        value = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('add', value, drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', ...
            indexed_component(input, ':', source_column), ...
            rotation(source_column, column)));
    end
    output = set_column(output, column, value);
end
end

function value = indexed_component(array, rows, column)
if ischar(rows) && strcmp(rows, ':')
    rows = 1:size(array.mantissa, 1);
end
value = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('from_parts', ...
    array.mantissa(rows, column), array.exponent2(rows, column));
end

function array = set_column(array, column, value)
array.mantissa(:, column) = value.mantissa;
array.exponent2(:, column) = value.exponent2;
end

function array = set_mode(array, mode_index, value)
array.mantissa(:, :, mode_index) = value.mantissa;
array.exponent2(:, :, mode_index) = value.exponent2;
end

function array = set_coefficient(array, ring, component_index, ...
        mode_index, value)
array.mantissa(ring, component_index, mode_index) = value.mantissa;
array.exponent2(ring, component_index, mode_index) = value.exponent2;
end

function values = mode_slice(array, mode_index)
values = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('from_parts', ...
    array.mantissa(:, :, mode_index), ...
    array.exponent2(:, :, mode_index));
end

function values = selected_modes(array, selected_indices)
values = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('from_parts', ...
    array.mantissa(:, :, selected_indices), ...
    array.exponent2(:, :, selected_indices));
end

function vector = set_vector_value(vector, index, value)
vector.mantissa(index) = value.mantissa;
vector.exponent2(index) = value.exponent2;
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
