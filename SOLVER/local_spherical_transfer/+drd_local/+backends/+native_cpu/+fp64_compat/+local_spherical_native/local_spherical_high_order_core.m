function [E_global, H_global, result] = local_spherical_high_order_core( ...
        target_surface, source_surface, source_current_global, phys, options)
%LOCAL_SPHERICAL_HIGH_ORDER_CORE Blocked sparse-m local Green operator.
%
% All source points must be outside a sphere that contains every target
% point.  Source and target surfaces must be full uniform azimuthal ring
% grids about the local z axis selected by options.global_to_local_rotation.
% Input and output use the same time convention.  H-only is the default.

    if nargin < 5 || isempty(options), options = struct(); end
    root = fileparts(mfilename('fullpath'));
    add_native_path(root);
    options = normalize_options(options);
    options.native_root = root;
    require_native_backends();
    [source_xyz, source_weights, source_radial_index, source_current] = ...
        validate_source(source_surface, source_current_global);
    [target_xyz, target_radial_index] = validate_target(target_surface);

    started = tic;
    source_local = bsxfun(@minus, source_xyz, options.center_xyz_m) * ...
        options.global_to_local_rotation;
    target_local = bsxfun(@minus, target_xyz, options.center_xyz_m) * ...
        options.global_to_local_rotation;
    current_local = source_current * options.global_to_local_rotation;
    if strcmp(options.time_convention, 'exp(+iwt)')
        current_internal = conj(current_local);
        output_requires_conjugation = true;
    else
        current_internal = current_local;
        output_requires_conjugation = false;
    end

    preparation_started = tic;
    source_ring = prepare_compact_ring_spectrum( ...
        source_local, source_weights, source_radial_index, ...
        current_internal, options.N);
    source_ring.kr = phys.k .* source_ring.radius;
    [internal_m, mode_columns, mode_detail] = select_modes( ...
        source_ring, options);
    target_ring = prepare_target_rings(target_local, target_radial_index);
    preparation_s = toc(preparation_started);

    source_radius_min = min(source_ring.radius);
    target_radius_max = max(target_ring.radius);
    if target_radius_max >= source_radius_min
        error('DRD:ModalInteriorDomain', ...
            ['The target sphere is not strictly inside every source point: ', ...
             'target max %.9g m, source min %.9g m.'], ...
            target_radius_max, source_radius_min);
    end
    if min(source_ring.kr) <= options.N + 21
        error('DRD:ModalInteriorNeumannRange', ...
            ['The initial high-order Neumann backend requires every source ', ...
             'kr to exceed N+21. Minimum kr %.9g, N %d.'], ...
            min(source_ring.kr), options.N);
    end

    projection_started = tic;
    [Q1, Q2, projection] = project_source_blocks( ...
        source_ring, internal_m, mode_columns, phys, options);
    projection_s = toc(projection_started);

    evaluation_started = tic;
    [E_internal_local, H_internal_local, evaluation] = ...
        evaluate_target_rings(target_local, target_ring, internal_m, ...
        Q1, Q2, phys, options);
    evaluation_s = toc(evaluation_started);
    if output_requires_conjugation
        H_local = conj(H_internal_local);
        if options.calculate_electric, E_local = conj(E_internal_local);
        else, E_local = []; end
    else
        H_local = H_internal_local;
        if options.calculate_electric, E_local = E_internal_local;
        else, E_local = []; end
    end
    H_global = H_local * options.global_to_local_rotation.';
    if options.calculate_electric
        E_global = E_local * options.global_to_local_rotation.';
    else
        E_global = [];
    end

    result = struct( ...
        'method', 'modal_ring_interior_green_high_order_fp64', ...
        'N', options.N, 'input_m_values', input_modes( ...
            internal_m, options.time_convention), ...
        'internal_m_values', internal_m, ...
        'mode_selection', mode_detail, ...
        'center_xyz_m', options.center_xyz_m, ...
        'global_to_local_rotation', options.global_to_local_rotation, ...
        'source_radius_min_m', source_radius_min, ...
        'source_radius_max_m', max(source_ring.radius), ...
        'target_radius_max_m', target_radius_max, ...
        'separation_ratio', target_radius_max ./ source_radius_min, ...
        'source_ring_count', source_ring.count, ...
        'target_ring_count', target_ring.count, ...
        'source_point_count', size(source_xyz, 1), ...
        'target_point_count', size(target_xyz, 1), ...
        'Q1', Q1, 'Q2', Q2, ...
        'calculate_electric', options.calculate_electric, ...
        'time_convention', options.time_convention, ...
        'preparation_seconds', preparation_s, ...
        'projection_seconds', projection_s, ...
        'evaluation_seconds', evaluation_s, ...
        'elapsed_seconds', toc(started), ...
        'projection', projection, 'evaluation', evaluation, ...
        'source_radial_family', 'outgoing_h1_equals_j_plus_i_y', ...
        'target_radial_family', 'regular_j', ...
        'operator_class', 'local_expansion_of_dyadic_green_kernel');
end

function options = normalize_options(options)
    required = {'N'};
    if ~all(isfield(options, required))
        error('DRD:ModalInteriorOptions', 'options.N is required.');
    end
    defaults = struct('center_xyz_m', [0, 0, 0], ...
        'global_to_local_rotation', eye(3), 'm_values', [], ...
        'mode_relative_energy_tolerance', 1e-20, ...
        'calculate_electric', false, 'time_convention', 'exp(+iwt)', ...
        'radial_block_target_bytes', 384 .* 1024.^2, ...
        'backend', 'auto', 'progress', true);
    names = fieldnames(defaults);
    for index = 1:numel(names)
        if ~isfield(options, names{index}) || isempty(options.(names{index}))
            options.(names{index}) = defaults.(names{index});
        end
    end
    validateattributes(options.N, {'numeric'}, ...
        {'real', 'finite', 'scalar', 'integer', 'positive'});
    validateattributes(options.center_xyz_m, {'numeric'}, ...
        {'real', 'finite', 'vector', 'numel', 3});
    validateattributes(options.global_to_local_rotation, {'numeric'}, ...
        {'real', 'finite', 'size', [3, 3]});
    if norm(options.global_to_local_rotation.' * ...
            options.global_to_local_rotation - eye(3), 'fro') > 1e-10 || ...
            det(options.global_to_local_rotation) < 1 - 1e-10
        error('DRD:ModalInteriorRotation', ...
            'global_to_local_rotation must be a proper orthonormal rotation.');
    end
    if ~isempty(options.m_values)
        validateattributes(options.m_values, {'numeric'}, ...
            {'real', 'finite', 'vector', 'integer'});
    end
    if ~any(strcmp(options.time_convention, {'exp(+iwt)', 'exp(-iwt)'}))
        error('DRD:ModalInteriorTime', ...
            'time_convention must be exp(+iwt) or exp(-iwt).');
    end
    options.N = double(options.N);
    options.center_xyz_m = double(options.center_xyz_m(:).');
    options.global_to_local_rotation = ...
        double(options.global_to_local_rotation);
    options.m_values = unique(double(options.m_values(:).'), 'stable');
    options.calculate_electric = logical(options.calculate_electric);
    options.progress = logical(options.progress);
    options.backend = lower(char(options.backend));
end

function add_native_path(root)
    if exist('OCTAVE_VERSION', 'builtin') ~= 0
        native = drd_local.resource_path(root, 'bin', 'octave');
    else
        native = drd_local.resource_path(root, 'bin', 'matlab');
    end
    if exist(native, 'dir') == 7,  end
end

function require_native_backends()
    required = {'po_modal_interior_neumann_batch_mex', ...
        'po_modal_interior_regular_ring_mex', ...
        'swe_regular_radial_batch_mex', 'swe_current_ring_mex'};
    for index = 1:numel(required)
        if drd_local.native('exists', 'backends/native_cpu/fp64_compat/local_spherical_native/local_spherical_high_order_core.m', required{index}, 'file') ~= 3
            error('DRD:ModalInteriorNativeMissing', ...
                'Required native backend is missing: %s.', required{index});
        end
    end
end

function [xyz, weights, radial_index, current] = ...
        validate_source(surface, current)
    required = {'x_global', 'integration_weight', 'radial_index'};
    if ~isstruct(surface) || ~all(isfield(surface, required))
        error('DRD:ModalInteriorSource', ...
            'Source needs x_global, integration_weight and radial_index.');
    end
    xyz = double(surface.x_global);
    weights = double(surface.integration_weight(:));
    radial_index = double(surface.radial_index(:));
    current = complex(double(current));
    count = size(xyz, 1);
    if size(xyz, 2) ~= 3 || size(current, 1) ~= count || ...
            size(current, 2) ~= 3 || numel(weights) ~= count || ...
            numel(radial_index) ~= count
        error('DRD:ModalInteriorSourceShape', 'Inconsistent source arrays.');
    end
    if any(weights <= 0) || any(~isfinite(weights)) || ...
            any(~isfinite(xyz(:))) || any(~isfinite(real(current(:)))) || ...
            any(~isfinite(imag(current(:))))
        error('DRD:ModalInteriorSourceFinite', 'Invalid source values.');
    end
end

function [xyz, radial_index] = validate_target(surface)
    required = {'x_global', 'radial_index'};
    if ~isstruct(surface) || ~all(isfield(surface, required))
        error('DRD:ModalInteriorTarget', ...
            'Target needs x_global and radial_index.');
    end
    xyz = double(surface.x_global);
    radial_index = double(surface.radial_index(:));
    if size(xyz, 2) ~= 3 || size(xyz, 1) ~= numel(radial_index) || ...
            any(~isfinite(xyz(:)))
        error('DRD:ModalInteriorTargetShape', 'Invalid target arrays.');
    end
end

function ring = prepare_compact_ring_spectrum( ...
        xyz, weights, radial_index, current, N)
    ring_ids = unique(radial_index, 'stable');
    ring_count = numel(ring_ids);
    rows_by_ring = cell(ring_count, 1);
    phi_count = zeros(ring_count, 1);
    for ring_number = 1:ring_count
        rows_by_ring{ring_number} = find(radial_index == ring_ids(ring_number));
        phi_count(ring_number) = numel(rows_by_ring{ring_number});
    end
    maximum_resolved = min(N, max(floor((phi_count - 1) ./ 2)));
    m_values = (-maximum_resolved:maximum_resolved).';
    mode_count = numel(m_values);
    radius = zeros(ring_count, 1);
    theta = zeros(ring_count, 1);
    J_r = complex(zeros(ring_count, mode_count));
    J_theta = complex(zeros(ring_count, mode_count));
    J_phi = complex(zeros(ring_count, mode_count));
    for ring_number = 1:ring_count
        rows = rows_by_ring{ring_number};
        relative = xyz(rows, :);
        point_radius = sqrt(sum(relative.^2, 2));
        point_theta = atan2(hypot(relative(:, 1), relative(:, 2)), ...
            relative(:, 3));
        point_phi = mod(atan2(relative(:, 2), relative(:, 1)), 2 .* pi);
        [point_phi, order] = sort(point_phi);
        point_radius = point_radius(order);
        point_theta = point_theta(order);
        point_weights = weights(rows(order));
        point_current = current(rows(order), :);
        count = numel(rows);
        radius(ring_number) = mean(point_radius);
        theta(ring_number) = mean(point_theta);
        tolerance = 2e-10 .* max(1, radius(ring_number));
        if max(abs(point_radius - radius(ring_number))) > tolerance || ...
                max(abs(point_theta - theta(ring_number))) > 2e-10
            error('DRD:ModalInteriorSourceRing', ...
                'Each source ring must have constant radius and theta.');
        end
        if count > 1 && ...
                max(abs(diff(point_phi) - 2 .* pi ./ count)) > 5e-9
            error('DRD:ModalInteriorSourcePhi', ...
                'Each source ring needs uniform full-azimuth sampling.');
        end
        st = sin(point_theta); ct = cos(point_theta);
        cp = cos(point_phi); sp = sin(point_phi);
        jr = point_current(:, 1) .* st .* cp + ...
            point_current(:, 2) .* st .* sp + point_current(:, 3) .* ct;
        jt = point_current(:, 1) .* ct .* cp + ...
            point_current(:, 2) .* ct .* sp - point_current(:, 3) .* st;
        jp = -point_current(:, 1) .* sp + point_current(:, 2) .* cp;
        local_maximum = min(N, floor((count - 1) ./ 2));
        resolved = -local_maximum:local_maximum;
        columns = resolved + maximum_resolved + 1;
        fft_index = mod(resolved, count) + 1;
        phase = exp(-1i .* resolved .* point_phi(1));
        jr_fft = fft(jr .* point_weights);
        jt_fft = fft(jt .* point_weights);
        jp_fft = fft(jp .* point_weights);
        J_r(ring_number, columns) = phase .* jr_fft(fft_index).';
        J_theta(ring_number, columns) = phase .* jt_fft(fft_index).';
        J_phi(ring_number, columns) = phase .* jp_fft(fft_index).';
    end
    ring = struct('count', ring_count, 'radius', radius, ...
        'theta', theta, 'kr', [], 'phi_point_count', phi_count, ...
        'm_values', m_values, 'J_r', J_r, 'J_theta', J_theta, ...
        'J_phi', J_phi);
end

function [active_m, columns, detail] = select_modes(ring, options)
    energy = sum(abs(ring.J_r).^2 + abs(ring.J_theta).^2 + ...
        abs(ring.J_phi).^2, 1).';
    total_energy = sum(energy);
    if ~isempty(options.m_values)
        requested_internal = internal_modes( ...
            options.m_values, options.time_convention);
        selected = ismember(ring.m_values, requested_internal);
        missing = setdiff(requested_internal, ring.m_values);
        if ~isempty(missing)
            error('DRD:ModalInteriorUnresolvedMode', ...
                'Requested internal m values are not resolved by source phi.');
        end
        source = 'explicit_input_modes';
        threshold = NaN;
    else
        threshold = options.mode_relative_energy_tolerance .* max(energy);
        selected = energy > threshold;
        if ~any(selected), [~, strongest] = max(energy); selected(strongest) = true; end
        source = 'measured_current_spectrum';
    end
    columns = find(selected);
    active_m = ring.m_values(columns).';
    if any(abs(active_m) > options.N)
        error('DRD:ModalInteriorOrder', 'N is below an active |m|.');
    end
    detail = struct('selection_source', source, ...
        'resolved_m_values', ring.m_values, 'energy_by_m', energy, ...
        'relative_energy_by_m', energy ./ max(total_energy, realmin), ...
        'threshold', threshold, ...
        'discarded_energy_ratio', sum(energy(~selected)) ./ ...
            max(total_energy, realmin));
end

function modes = internal_modes(input, convention)
    if strcmp(convention, 'exp(+iwt)'), modes = -input;
    else, modes = input; end
end

function modes = input_modes(internal, convention)
    if strcmp(convention, 'exp(+iwt)'), modes = -internal;
    else, modes = internal; end
end

function ring = prepare_target_rings(xyz, radial_index)
    ring_ids = unique(radial_index, 'stable');
    ring_count = numel(ring_ids);
    radius = zeros(ring_count, 1);
    theta = zeros(ring_count, 1);
    point_ring = zeros(size(radial_index));
    for ring_number = 1:ring_count
        rows = find(radial_index == ring_ids(ring_number));
        point_ring(rows) = ring_number;
        point_radius = sqrt(sum(xyz(rows, :).^2, 2));
        point_theta = atan2(hypot(xyz(rows, 1), xyz(rows, 2)), ...
            xyz(rows, 3));
        radius(ring_number) = mean(point_radius);
        theta(ring_number) = mean(point_theta);
        tolerance = 2e-10 .* max(1, radius(ring_number));
        if max(abs(point_radius - radius(ring_number))) > tolerance || ...
                max(abs(point_theta - theta(ring_number))) > 2e-10
            error('DRD:ModalInteriorTargetRing', ...
                'Each target ring must have constant radius and theta.');
        end
    end
    ring = struct('count', ring_count, 'radius', radius, 'theta', theta, ...
        'point_ring', point_ring);
end

function [Q1, Q2, detail] = project_source_blocks( ...
        ring, active_m, mode_columns, phys, options)
    ring.kr = phys.k .* ring.radius;
    active_count = numel(active_m);
    Q1 = complex(zeros(active_count, options.N));
    Q2 = complex(zeros(active_count, options.N));
    correction_Q1 = complex(zeros(active_count, options.N));
    correction_Q2 = complex(zeros(active_count, options.N));
    bytes_per_ring = 32 .* double(options.N);
    block_size = max(1, min(512, floor( ...
        options.radial_block_target_bytes ./ max(bytes_per_ring, 1))));
    block_size = min(block_size, ring.count);
    starts = 1:block_size:ring.count;
    radial_seconds = 0;
    projector_seconds = 0;
    maximum_y_residual = 0;
    maximum_y_magnitude = 0;
    for block_index = 1:numel(starts)
        first = starts(block_index);
        last = min(ring.count, first + block_size - 1);
        rows = first:last;
        radial_started = tic;
        [regular, regular_two, regular_diagnostics] = ...
            drd_local.native('call', 'backends/native_cpu/fp64_compat/local_spherical_native/local_spherical_high_order_core.m', 'swe_regular_radial_batch_mex',  ...
            double(options.N), ring.kr(rows), 96);
        [neumann, neumann_two, neumann_diagnostics] = ...
            drd_local.native('call', 'backends/native_cpu/fp64_compat/local_spherical_native/local_spherical_high_order_core.m', 'po_modal_interior_neumann_batch_mex',  ...
            double(options.N), ring.kr(rows));
        radial_seconds = radial_seconds + toc(radial_started);
        if any(regular_diagnostics(:, 7) ~= 0)
            error('DRD:ModalInteriorRegularFailure', ...
                'Regular source radial generation overflowed.');
        end
        if any(neumann_diagnostics(:, 4) ~= 0) || ...
                any(neumann_diagnostics(:, 3) ~= 0)
            error('DRD:ModalInteriorNeumannFailure', ...
                'Neumann radial generation failed or entered an unsafe range.');
        end
        maximum_y_residual = max(maximum_y_residual, ...
            max(neumann_diagnostics(:, 1)));
        maximum_y_magnitude = max(maximum_y_magnitude, ...
            max(neumann_diagnostics(:, 2)));
        projector_started = tic;
        [j_Q1, j_Q2] = project_block(regular, regular_two, rows, ...
            ring, active_m, mode_columns, phys, options);
        [y_Q1, y_Q2] = project_block(neumann, neumann_two, rows, ...
            ring, active_m, mode_columns, phys, options);
        projector_seconds = projector_seconds + toc(projector_started);
        block_Q1 = j_Q1 + 1i .* y_Q1;
        block_Q2 = j_Q2 + 1i .* y_Q2;
        [Q1, correction_Q1] = compensated_add( ...
            Q1, correction_Q1, block_Q1);
        [Q2, correction_Q2] = compensated_add( ...
            Q2, correction_Q2, block_Q2);
        if options.progress
            fprintf(['Modaler Innenraum-Green: Quellenblock %d/%d ', ...
                '(%.1f%%)\n'], block_index, numel(starts), ...
                100 .* block_index ./ numel(starts));
        end
    end
    detail = struct('backend', projection_backend(options), ...
        'block_size', block_size, 'block_count', numel(starts), ...
        'radial_seconds', radial_seconds, ...
        'projector_seconds', projector_seconds, ...
        'maximum_neumann_recurrence_residual', maximum_y_residual, ...
        'maximum_neumann_magnitude', maximum_y_magnitude, ...
        'combination', 'Q_j_plus_i_Q_y');
end

function [Q1, Q2] = project_block(radial, radial_two, rows, ring, ...
        active_m, mode_columns, phys, options)
    backend = projection_backend(options);
    if strcmp(backend, 'cuda')
        library = drd_local.resource_path(options.native_root, 'bin', ...
            'swe_cuda_current_ring_backend.dll');
        [Q1, Q2, ~] = drd_local.native('call', 'backends/native_cpu/fp64_compat/local_spherical_native/local_spherical_high_order_core.m', 'swe_cuda_current_ring_mex', library, ...
            double(options.N), phys.k, phys.eta_0_imp, ...
            ring.theta(rows), ring.kr(rows), radial, radial_two, ...
            ring.J_r(rows, mode_columns), ...
            ring.J_theta(rows, mode_columns), ...
            ring.J_phi(rows, mode_columns), double(active_m));
    else
        [Q1, Q2, ~] = drd_local.native('call', 'backends/native_cpu/fp64_compat/local_spherical_native/local_spherical_high_order_core.m', 'swe_current_ring_mex', double(options.N), ...
            phys.k, phys.eta_0_imp, ring.theta(rows), ring.kr(rows), ...
            radial, radial_two, ring.J_r(rows, mode_columns), ...
            ring.J_theta(rows, mode_columns), ...
            ring.J_phi(rows, mode_columns), double(active_m));
    end
end

function backend = projection_backend(options)
    if strcmp(options.backend, 'cuda') || ...
            (strcmp(options.backend, 'auto') && ...
            drd_local.native('exists', 'backends/native_cpu/fp64_compat/local_spherical_native/local_spherical_high_order_core.m', 'swe_cuda_current_ring_mex', 'file') == 3 && ...
            drd_local.native('exists', 'backends/native_cpu/fp64_compat/local_spherical_native/local_spherical_high_order_core.m', drd_local.resource_path(options.native_root, 'bin', ...
                'swe_cuda_current_ring_backend.dll'), 'file') == 2)
        backend = 'cuda';
    else
        backend = 'native';
    end
end

function [sum_value, correction] = compensated_add( ...
        sum_value, correction, value)
    adjusted = value - correction;
    next = sum_value + adjusted;
    correction = (next - sum_value) - adjusted;
    sum_value = next;
end

function [E_local, H_local, detail] = evaluate_target_rings( ...
        target_xyz, ring, internal_m, Q1, Q2, phys, options)
    [Hr, Ht, Hp, Er, Et, Ep, status, native_seconds] = ...
        drd_local.native('call', 'backends/native_cpu/fp64_compat/local_spherical_native/local_spherical_high_order_core.m', 'po_modal_interior_regular_ring_mex', double(options.N), phys.k, ...
        phys.eta_0_imp, ring.radius, ring.theta, double(internal_m), ...
        Q1, Q2, double(options.calculate_electric));
    if any(status ~= 0)
        error('DRD:ModalInteriorTargetRadial', ...
            '%d target rings failed regular radial evaluation.', ...
            sum(status ~= 0));
    end
    phi = atan2(target_xyz(:, 2), target_xyz(:, 1));
    phase = exp(1i .* phi .* internal_m);
    rows = ring.point_ring;
    H_spherical = [sum(Hr(rows, :) .* phase, 2), ...
        sum(Ht(rows, :) .* phase, 2), sum(Hp(rows, :) .* phase, 2)];
    point_theta = ring.theta(rows);
    H_local = spherical_to_cartesian(H_spherical, point_theta, phi);
    if options.calculate_electric
        E_spherical = [sum(Er(rows, :) .* phase, 2), ...
            sum(Et(rows, :) .* phase, 2), sum(Ep(rows, :) .* phase, 2)];
        E_local = spherical_to_cartesian(E_spherical, point_theta, phi);
    else
        E_local = [];
    end
    detail = struct('native_seconds', native_seconds, ...
        'evaluated_meridian_points', ring.count, ...
        'reconstructed_target_points', size(target_xyz, 1), ...
        'active_mode_count', numel(internal_m), ...
        'electric_skipped', ~options.calculate_electric);
end

function xyz = spherical_to_cartesian(spherical, theta, phi)
    st = sin(theta); ct = cos(theta); cp = cos(phi); sp = sin(phi);
    xyz = [spherical(:, 1) .* st .* cp + ...
        spherical(:, 2) .* ct .* cp - spherical(:, 3) .* sp, ...
        spherical(:, 1) .* st .* sp + ...
        spherical(:, 2) .* ct .* sp + spherical(:, 3) .* cp, ...
        spherical(:, 1) .* ct - spherical(:, 2) .* st];
end
