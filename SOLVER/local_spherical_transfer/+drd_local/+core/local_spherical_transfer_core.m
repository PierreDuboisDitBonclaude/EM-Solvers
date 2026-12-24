function [E_xyz, H_xyz, result] = local_spherical_transfer_core( ...
        observation_xyz, source_surface, source_current_xyz, phys, options)
%LOCAL_SPHERICAL_TRANSFER_CORE Local expansion of an exterior Green source.
%
% This additive validation backend represents the electric-current Green
% field inside a source-free sphere by regular vector spherical waves.  All
% source points must be farther from options.center_xyz_m than every target
% point.  It does not call or modify the established outgoing SWE path.

    if nargin < 5 || isempty(options), options = struct(); end
    options = normalize_options(options);
    [observation_xyz, source_xyz, weights, radial_index, current_xyz] = ...
        validate_inputs(observation_xyz, source_surface, ...
        source_current_xyz, options);

    started = tic;
    internal_current = conj(current_xyz);
    input_m_values = options.m_values;
    internal_m_values = -input_m_values;
    ring = prepare_ring_spectrum(source_xyz, weights, radial_index, ...
        internal_current, options.center_xyz_m, options.N);
    source_radius_min = min(ring.radius);
    target_relative = bsxfun(@minus, observation_xyz, options.center_xyz_m);
    target_radius = sqrt(sum(target_relative.^2, 2));
    if max(target_radius) >= source_radius_min
        error('local_spherical_transfer:Domain', ...
            ['Every target must be strictly closer to the expansion center ', ...
             'than every source point.']);
    end
    if any(abs(internal_m_values) > options.N)
        error('local_spherical_transfer:Modes', ...
            'All requested m values must lie in [-N,N].');
    end

    projection_started = tic;
    [Q1, Q2, regular_diagnostic] = analyze_exterior_sources( ...
        ring, phys, options.N, internal_m_values, ...
        options.source_hankel_family);
    Q1 = options.q1_factor .* Q1;
    Q2 = options.q2_factor .* Q2;
    projection_s = toc(projection_started);

    evaluation_started = tic;
    [E_internal, H_internal] = evaluate_regular_local( ...
        target_relative, Q1, Q2, phys, options.N, internal_m_values);
    evaluation_s = toc(evaluation_started);
    E_xyz = conj(E_internal);
    H_xyz = conj(H_internal);

    result = struct( ...
        'method', 'modal_ring_interior_green_portable_fp64', ...
        'N', options.N, 'input_m_values', input_m_values, ...
        'internal_m_values', internal_m_values, ...
        'center_xyz_m', options.center_xyz_m, ...
        'source_radius_min_m', source_radius_min, ...
        'source_radius_max_m', max(ring.radius), ...
        'target_radius_max_m', max(target_radius), ...
        'separation_ratio', max(target_radius) ./ source_radius_min, ...
        'Q1', Q1, 'Q2', Q2, ...
        'regular_projection_diagnostic', regular_diagnostic, ...
        'projection_seconds', projection_s, ...
        'evaluation_seconds', evaluation_s, ...
        'elapsed_seconds', toc(started), ...
        'input_time_convention', 'exp(+iwt)', ...
        'internal_time_convention', 'exp(-iwt)', ...
        'source_radial_family', options.source_hankel_family, ...
        'q1_factor', options.q1_factor, 'q2_factor', options.q2_factor, ...
        'target_radial_family', 'regular_spherical_bessel_j');
end

function options = normalize_options(options)
    if ~isfield(options, 'center_xyz_m') || isempty(options.center_xyz_m)
        options.center_xyz_m = [0, 0, 0];
    end
    if ~isfield(options, 'N') || isempty(options.N), options.N = 20; end
    if ~isfield(options, 'm_values') || isempty(options.m_values)
        options.m_values = -options.N:options.N;
    end
    if ~isfield(options, 'source_hankel_family') || ...
            isempty(options.source_hankel_family)
        options.source_hankel_family = 'h1';
    end
    if ~isfield(options, 'q1_factor') || isempty(options.q1_factor)
        options.q1_factor = 1;
    end
    if ~isfield(options, 'q2_factor') || isempty(options.q2_factor)
        options.q2_factor = 1;
    end
    validateattributes(options.center_xyz_m, {'numeric'}, ...
        {'real', 'finite', 'vector', 'numel', 3});
    validateattributes(options.N, {'numeric'}, ...
        {'real', 'finite', 'scalar', 'integer', 'positive'});
    validateattributes(options.m_values, {'numeric'}, ...
        {'real', 'finite', 'vector', 'integer'});
    options.center_xyz_m = double(options.center_xyz_m(:).');
    options.N = double(options.N);
    options.m_values = unique(double(options.m_values(:).'), 'stable');
    options.source_hankel_family = lower(char(options.source_hankel_family));
    if ~any(strcmp(options.source_hankel_family, {'h1', 'h2'}))
        error('local_spherical_transfer:HankelFamily', ...
            'source_hankel_family must be h1 or h2.');
    end
    validateattributes(options.q1_factor, {'numeric'}, {'finite', 'scalar'});
    validateattributes(options.q2_factor, {'numeric'}, {'finite', 'scalar'});
end

function [observation_xyz, source_xyz, weights, radial_index, current_xyz] = ...
        validate_inputs(observation_xyz, source_surface, current_xyz, options)
    validateattributes(observation_xyz, {'numeric'}, ...
        {'real', 'finite', '2d', 'ncols', 3, 'nonempty'});
    required = {'x_global', 'integration_weight', 'radial_index'};
    if ~isstruct(source_surface) || ~all(isfield(source_surface, required))
        error('local_spherical_transfer:Surface', ...
            'Source surface needs x_global, integration_weight and radial_index.');
    end
    source_xyz = double(source_surface.x_global);
    weights = double(source_surface.integration_weight(:));
    radial_index = double(source_surface.radial_index(:));
    current_xyz = complex(double(current_xyz));
    point_count = size(source_xyz, 1);
    if size(source_xyz, 2) ~= 3 || size(current_xyz, 1) ~= point_count || ...
            size(current_xyz, 2) ~= 3 || numel(weights) ~= point_count || ...
            numel(radial_index) ~= point_count
        error('local_spherical_transfer:Shape', ...
            'Source points, currents, weights and ring indices are inconsistent.');
    end
    if any(~isfinite(real(current_xyz(:)))) || ...
            any(~isfinite(imag(current_xyz(:)))) || any(weights <= 0) || ...
            any(radial_index < 1) || any(radial_index ~= round(radial_index))
        error('local_spherical_transfer:Finite', 'Invalid source-current data.');
    end
    if options.N < max(abs(options.m_values))
        error('local_spherical_transfer:Modes', 'N is smaller than a requested m value.');
    end
    observation_xyz = double(observation_xyz);
end

function ring = prepare_ring_spectrum( ...
        xyz, weights, radial_index, current_xyz, center, N)
    ring_ids = unique(radial_index, 'stable');
    ring_count = numel(ring_ids);
    mode_count = 2 .* N + 1;
    radius = zeros(ring_count, 1);
    theta = zeros(ring_count, 1);
    phi_count = zeros(ring_count, 1);
    J_r = complex(zeros(ring_count, mode_count));
    J_theta = complex(zeros(ring_count, mode_count));
    J_phi = complex(zeros(ring_count, mode_count));

    for ring_number = 1:ring_count
        rows = find(radial_index == ring_ids(ring_number));
        relative = bsxfun(@minus, xyz(rows, :), center);
        point_radius = sqrt(sum(relative.^2, 2));
        point_theta = acos(max(-1, min(1, relative(:, 3) ./ point_radius)));
        point_phi = mod(atan2(relative(:, 2), relative(:, 1)), 2 .* pi);
        [point_phi, order] = sort(point_phi);
        point_radius = point_radius(order);
        point_theta = point_theta(order);
        point_weights = weights(rows(order));
        point_current = current_xyz(rows(order), :);
        count = numel(rows);
        phi_count(ring_number) = count;
        radius(ring_number) = mean(point_radius);
        theta(ring_number) = mean(point_theta);
        tolerance = 2e-10 .* max(1, radius(ring_number));
        if max(abs(point_radius - radius(ring_number))) > tolerance || ...
                max(abs(point_theta - theta(ring_number))) > 2e-10
            error('local_spherical_transfer:RingGeometry', ...
                'Each source ring must have constant radius and theta.');
        end
        if max(abs(diff(point_phi) - 2 .* pi ./ count)) > 2e-9
            error('local_spherical_transfer:RingPhi', ...
                'Each source ring requires uniform full-azimuth sampling.');
        end

        st = sin(point_theta);
        ct = cos(point_theta);
        cp = cos(point_phi);
        sp = sin(point_phi);
        jr = point_current(:, 1) .* st .* cp + ...
            point_current(:, 2) .* st .* sp + point_current(:, 3) .* ct;
        jt = point_current(:, 1) .* ct .* cp + ...
            point_current(:, 2) .* ct .* sp - point_current(:, 3) .* st;
        jp = -point_current(:, 1) .* sp + point_current(:, 2) .* cp;

        maximum_resolved = min(N, floor((count - 1) ./ 2));
        resolved_m = -maximum_resolved:maximum_resolved;
        columns = resolved_m + N + 1;
        fft_index = mod(resolved_m, count) + 1;
        phase = exp(-1i .* resolved_m .* point_phi(1));
        jr_spectrum = fft(jr .* point_weights);
        jt_spectrum = fft(jt .* point_weights);
        jp_spectrum = fft(jp .* point_weights);
        J_r(ring_number, columns) = phase .* jr_spectrum(fft_index).';
        J_theta(ring_number, columns) = phase .* jt_spectrum(fft_index).';
        J_phi(ring_number, columns) = phase .* jp_spectrum(fft_index).';
    end
    ring = struct('count', ring_count, 'radius', radius, 'theta', theta, ...
        'phi_count', phi_count, 'J_r', J_r, 'J_theta', J_theta, ...
        'J_phi', J_phi);
end

function [Q1, Q2, diagnostic] = analyze_exterior_sources( ...
        ring, phys, N, m_values, source_hankel_family)
    [h1, h1_derivative, h2, h2_derivative, regular, regular_derivative] = ...
        source_radial_functions(phys.k .* ring.radius, N);
    if strcmp(source_hankel_family, 'h1')
        source_radial = h1;
        source_radial_two = h1_derivative;
    else
        source_radial = h2;
        source_radial_two = h2_derivative;
    end
    [Q1, Q2] = project_sources( ...
        ring, phys, N, m_values, source_radial, source_radial_two);
    [regular_Q1, regular_Q2] = project_sources( ...
        ring, phys, N, m_values, regular, regular_derivative);
    diagnostic = struct('Q1', regular_Q1, 'Q2', regular_Q2, ...
        'radial_family', 'regular_spherical_bessel_j');
end

function [Q1, Q2] = project_sources( ...
        ring, phys, N, m_values, radial_values, radial_two_values)
    mode_count = numel(m_values);
    Q1 = complex(zeros(mode_count, N));
    Q2 = complex(zeros(mode_count, N));
    alpha = drd_local.core.local_spherical_alpha(N);
    [P, D, V] = drd_local.core.local_spherical_angular_basis(N, ring.theta);
    kr = phys.k .* ring.radius;
    scale = -phys.k .* sqrt(phys.eta_0_imp);

    for mode_index = 1:mode_count
        m = m_values(mode_index);
        row = m + N + 1;
        current_r = ring.J_r(:, row);
        current_theta = ring.J_theta(:, row);
        current_phi = ring.J_phi(:, row);
        for n = max(1, abs(m)):N
            p = reshape(P(row, n, :), ring.count, 1);
            d = reshape(D(row, n, :), ring.count, 1);
            v = reshape(V(row, n, :), ring.count, 1);
            radial = radial_values(:, n);
            radial_two = radial_two_values(:, n);
            beta_radial = n .* (n + 1) .* radial ./ kr;
            sum_one = sum(radial .* ...
                (-1i .* v .* current_theta - d .* current_phi));
            sum_two = sum(beta_radial .* p .* current_r + ...
                radial_two .* (d .* current_theta - ...
                1i .* v .* current_phi));
            Q1(mode_index, n) = scale .* alpha(row, n) .* sum_one;
            Q2(mode_index, n) = scale .* alpha(row, n) .* sum_two;
        end
    end
end

function [h1, h1_two, h2, h2_two, regular, regular_two] = ...
        source_radial_functions(x, N)
    [h1, h1_two] = drd_local.core.high_order_spherical_radial('h1', 1:N, x);
    [h2, h2_two] = drd_local.core.high_order_spherical_radial('h2', 1:N, x);
    [regular, regular_two] = drd_local.core.high_order_spherical_radial('j', 1:N, x);
end

function [E_xyz, H_xyz] = evaluate_regular_local( ...
        xyz, Q1, Q2, phys, N, m_values)
    radius = sqrt(sum(xyz.^2, 2));
    if any(radius <= 0)
        error('local_spherical_transfer:Origin', ...
            'Portable validation targets must not lie at the expansion center.');
    end
    theta = acos(max(-1, min(1, xyz(:, 3) ./ radius)));
    phi = atan2(xyz(:, 2), xyz(:, 1));
    [P, D, V] = drd_local.core.local_spherical_angular_basis(N, theta);
    alpha = drd_local.core.local_spherical_alpha(N);
    point_count = size(xyz, 1);
    spherical_e = complex(zeros(point_count, 3));
    spherical_h = complex(zeros(point_count, 3));

    for point = 1:point_count
        [radial, radial_two] = radial_regular(phys.k .* radius(point), N);
        beta_radial = (1:N) .* ((1:N) + 1) .* radial ./ ...
            (phys.k .* radius(point));
        for mode_index = 1:numel(m_values)
            m = m_values(mode_index);
            row = m + N + 1;
            phase = exp(1i .* m .* phi(point));
            for n = max(1, abs(m)):N
                p = P(row, n, point);
                d = D(row, n, point);
                iv = 1i .* V(row, n, point);
                a = alpha(row, n);
                q1 = Q1(mode_index, n);
                q2 = Q2(mode_index, n);
                spherical_e(point, 1) = spherical_e(point, 1) + ...
                    phase .* a .* beta_radial(n) .* p .* q2;
                spherical_e(point, 2) = spherical_e(point, 2) + ...
                    phase .* a .* (radial(n) .* iv .* q1 + ...
                    radial_two(n) .* d .* q2);
                spherical_e(point, 3) = spherical_e(point, 3) + ...
                    phase .* a .* (-radial(n) .* d .* q1 + ...
                    radial_two(n) .* iv .* q2);
                spherical_h(point, 1) = spherical_h(point, 1) + ...
                    phase .* a .* beta_radial(n) .* p .* q1;
                spherical_h(point, 2) = spherical_h(point, 2) + ...
                    phase .* a .* (radial(n) .* iv .* q2 + ...
                    radial_two(n) .* d .* q1);
                spherical_h(point, 3) = spherical_h(point, 3) + ...
                    phase .* a .* (-radial(n) .* d .* q2 + ...
                    radial_two(n) .* iv .* q1);
            end
        end
    end

    spherical_e = spherical_e .* (phys.k .* sqrt(phys.eta_0_imp));
    spherical_h = spherical_h .* (-1i .* phys.k ./ sqrt(phys.eta_0_imp));
    E_xyz = spherical_to_cartesian(spherical_e, theta, phi);
    H_xyz = spherical_to_cartesian(spherical_h, theta, phi);
end

function [radial, radial_two] = radial_regular(x, N)
    [radial, radial_two] = drd_local.core.high_order_spherical_radial('j', 1:N, x);
end

function xyz = spherical_to_cartesian(spherical, theta, phi)
    st = sin(theta);
    ct = cos(theta);
    cp = cos(phi);
    sp = sin(phi);
    radial = spherical(:, 1);
    polar = spherical(:, 2);
    azimuthal = spherical(:, 3);
    xyz = [radial .* st .* cp + polar .* ct .* cp - azimuthal .* sp, ...
        radial .* st .* sp + polar .* ct .* sp + azimuthal .* cp, ...
        radial .* ct - polar .* st];
end
