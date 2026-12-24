function result = native_cluster(request, required_kind)
%MODAL_NATIVE Generatrix-only native RWG-Galerkin BoR-MoM backend.
%
% The dense reference solver revolves the complete triangle mesh in MATLAB.
% This backend retains one representative RWG orbit per meridian edge and
% performs the cyclic Green-function sum in native Double arithmetic.

    if nargin < 2, required_kind = 'open'; end
    if ~isstruct(request)
        error('DRD:BoRMomRequest', 'Request must be a struct.');
    end
    operation = lower(text_option(request, 'operation', 'solve'));
    switch operation
        case 'solve'
            result = solve_request(request, required_kind);
        case 'currents'
            require_fields(request, {'solution'});
            validate_solution(request.solution);
            if isfield(request, 'synthesis_phi_count')
                options = request.solution.options;
                options.synthesis_phi_count = integer_option(request, ...
                    'synthesis_phi_count', options.synthesis_phi_count, 4);
                result = sample_modal_current_surface( ...
                    request.solution.topology, request.solution.m_values, ...
                    request.solution.modal_coefficients, options);
            else
                result = request.solution.current_surface;
            end
        case 'farfield'
            require_fields(request, {'solution', 'direction_xyz'});
            result = farfield_request(request.solution, request.direction_xyz, request);
        case 'field'
            require_fields(request, {'solution', 'observation_xyz_m'});
            result = field_request(request.solution, request.observation_xyz_m, request);
        case 'mesh'
            require_fields(request, {'meridian_rho_z_m'});
            wavelength = 1;
            if isfield(request, 'frequency_hz')
                frequency_hz = double(request.frequency_hz);
                if ~isscalar(frequency_hz) || ~isfinite(frequency_hz) || ...
                        frequency_hz <= 0
                    error('DRD:BoRMomFrequency', ...
                        'frequency_hz must be positive when supplied.');
                end
                wavelength = make_physics(frequency_hz).lambda_m;
            end
            options = normalize_options(request, required_kind, wavelength);
            [result,profiles]=cluster_geometry(request,options,required_kind);
        otherwise
            error('DRD:BoRMomOperation', ...
                'Unknown modal BoR-MoM operation: %s.', operation);
    end
end

function solution = solve_request(request, required_kind)
    require_fields(request, {'frequency_hz', 'meridian_rho_z_m', 'incident'});
    frequency_hz = double(request.frequency_hz);
    if ~isscalar(frequency_hz) || ~isfinite(frequency_hz) || frequency_hz <= 0
        error('DRD:BoRMomFrequency', 'frequency_hz must be positive.');
    end
    physics = make_physics(frequency_hz);
    options = normalize_options(request, required_kind, physics.lambda_m);
    if ~strcmp(options.time_convention, 'exp(-iwt)')
        error('DRD:BoRMomNativeTime', ...
            'The modal_native backend currently requires exp(-iwt).');
    end
    [topology,profiles]=cluster_geometry(request,options,required_kind);
    modes = validate_modes(options.m_values, options.phi_count);
    rhs_started = tic;
    rhs = assemble_rhs(topology, physics, request.incident, modes, options);
    rhs_seconds = toc(rhs_started);
    assembly_started = tic;
    [impedance, native_timing] = native_assemble( ...
        topology, physics, modes, options, required_kind);
    assembly_seconds = toc(assembly_started);

    coefficients = complex(zeros(topology.edge_count, numel(modes)));
    residual = zeros(numel(modes), 1);
    condition_estimate = zeros(numel(modes), 1);
    solve_seconds = zeros(numel(modes), 1);
    for index = 1:numel(modes)
        matrix = impedance(:, :, index);
        condition_estimate(index) = rcond(matrix);
        started = tic;
        coefficients(:, index) = matrix \ rhs(:, index);
        solve_seconds(index) = toc(started);
        residual(index) = norm(matrix * coefficients(:, index) - ...
            rhs(:, index)) ./ max(norm(rhs(:, index)), realmin);
    end
    synthesis_started = tic;
    current_surface = sample_modal_current_surface( ...
        topology, modes, coefficients, options);
    synthesis_seconds = toc(synthesis_started);
    total_seconds = rhs_seconds + assembly_seconds + ...
        sum(solve_seconds) + synthesis_seconds;
    solution = struct( ...
        'kind', ['bor_mom_', required_kind, '_cluster_solution'], ...
        'schema_version', 2, 'solver_backend', 'modal_native', ...
        'formulation', 'EFIE-RWG-Galerkin-modal-generatrix', ...
        'surface_kind', required_kind, 'frequency_hz', frequency_hz, ...
        'physics', physics, 'time_convention', options.time_convention, ...
        'member_profiles', {profiles}, 'options', options, ...
        'm_values', modes, 'topology', topology, ...
        'modal_impedance', impedance, 'modal_rhs', rhs, ...
        'modal_coefficients', coefficients, ...
        'current_surface', current_surface, ...
        'diagnostics', struct( ...
            'modal_relative_residual', residual, ...
            'modal_reciprocal_condition_estimate', condition_estimate, ...
            'minimum_reciprocal_condition_estimate', min(condition_estimate), ...
            'profile_segment_count', sum(cellfun(@(p)size(p,1)-1,profiles)), ...
            'unknown_count_per_mode', topology.edge_count, ...
            'azimuth_quadrature_count', options.phi_count, ...
            'execution_backend', options.execution_backend, ...
            'native_threads_requested', options.native_threads, ...
            'rhs_seconds', rhs_seconds, ...
            'assembly_seconds', assembly_seconds, ...
            'cuda_host_to_device_seconds', ...
                native_timing.host_to_device_seconds, ...
            'cuda_kernel_seconds', native_timing.kernel_seconds, ...
            'cuda_device_to_host_seconds', ...
                native_timing.device_to_host_seconds, ...
            'cuda_library_total_seconds', native_timing.total_seconds, ...
            'cuda_device_count', native_timing.device_count, ...
            'solve_seconds', solve_seconds, ...
            'current_synthesis_seconds', synthesis_seconds, ...
            'accounted_total_seconds', total_seconds, ...
            'modal_matrix_bytes', 16 .* numel(impedance), ...
            'modal_rhs_bytes', 16 .* numel(rhs), ...
            'singular_rule', 'source-centred Duffy triangle split'));
end

function options = normalize_options(request, required_kind, wavelength)
    profile = double(request.meridian_rho_z_m);
    curve_length = sum(sqrt(sum(diff(profile, 1, 1).^2, 2)));
    rho_max = max(profile(:, 1));
    if wavelength <= 0, wavelength = max(curve_length, 1); end
    target_density = scalar_option(request, ...
        'target_unknowns_per_wavelength', 15);
    automatic_segments = max(8, ceil(target_density .* ...
        curve_length ./ wavelength ./ 3));
    options = struct();
    options.surface_kind = required_kind;
    options.meridian_segment_count = integer_option(request, ...
        'meridian_segment_count', automatic_segments, 2);
    automatic_phi = 32 .* ceil((4 .* pi .* rho_max ./ wavelength + 64) ./ 32);
    options.phi_count = integer_option(request, 'phi_count', ...
        max(32, automatic_phi), 8);
    if mod(options.phi_count, 2) ~= 0
        options.phi_count = options.phi_count + 1;
    end
    options.m_values = numeric_option(request, 'm_values', [-1, 1]);
    options.rhs_phi_count = integer_option(request, 'rhs_phi_count', ...
        max(16, 2 .* max(abs(options.m_values)) + 8), 8);
    options.synthesis_phi_count = integer_option(request, ...
        'synthesis_phi_count', max(8, 2 .* max(abs(options.m_values)) + 4), 4);
    options.near_distance_ratio = scalar_option(request, 'near_distance_ratio', 1.5);
    options.quadrature_order = integer_option(request, 'quadrature_order', 4, 2);
    options.near_quadrature_order = integer_option(request, 'near_quadrature_order', 7, 3);
    options.singular_quadrature_order = integer_option(request, 'singular_quadrature_order', 8, 3);
    options.field_quadrature_order = integer_option(request, 'field_quadrature_order', 5, 2);
    default_edge_grading_ratio = 1;
    options.edge_grading_ratio = scalar_option(request, ...
        'edge_grading_ratio', default_edge_grading_ratio);
    options.execution_backend = lower(text_option(request, ...
        'execution_backend', 'parallel_cpu'));
    if ~any(strcmp(options.execution_backend, ...
            {'single_cpu', 'parallel_cpu', 'cuda'}))
        error('DRD:BoRMomBackend', ...
            'execution_backend must be single_cpu, parallel_cpu, or cuda.');
    end
    options.native_threads = integer_option(request, 'native_threads', 0, 0);
    if strcmp(options.execution_backend, 'single_cpu')
        options.native_threads = 1;
    end
    options.time_convention = text_option(request, ...
        'time_convention', 'exp(-iwt)');
    options.closed_thickness_m = scalar_option(request, ...
        'closed_thickness_m', 0.002);
    options.closed_offset_sign = scalar_option(request, ...
        'closed_offset_sign', -1);
    if strcmp(required_kind,'closed') && all(profile(:,1)>1e-12*max(1,max(abs(profile(:)))))
        options.closed_thickness_m=scalar_option(request,'closed_thickness_m',.001);
        options.closed_offset_sign=scalar_option(request,'closed_offset_sign',1);
    end
    if options.closed_thickness_m <= 0 || options.near_distance_ratio <= 0 || ...
            options.edge_grading_ratio < 1
        error('DRD:BoRMomOptions', ...
            'Thickness and near ratio must be positive; grading ratio must be >= 1.');
    end
end

function profile = prepare_profile(input, options, required_kind)
    profile = double(input);
    if size(profile, 2) ~= 2 || size(profile, 1) < 2 || ...
            any(~isfinite(profile(:))) || any(profile(:, 1) < 0)
        error('DRD:BoRMomProfile', ...
            'meridian_rho_z_m must be finite N-by-2 data with rho >= 0.');
    end
    scale = max(1, max(abs(profile(:))));
    tolerance = 1e-12 .* scale;
    if any(sqrt(sum(diff(profile, 1, 1).^2, 2)) <= tolerance)
        error('DRD:BoRMomProfile', 'Consecutive profile points must differ.');
    end
    if strcmp(required_kind,'closed') && all(profile(:,1)>tolerance)
        profile=drd_boc_closed.annular_profile(profile,options);return;
    end
    if strcmp(required_kind, 'closed') && ...
            ~(profile(1, 1) <= tolerance && profile(end, 1) <= tolerance)
        profile = close_front_profile(profile, options.closed_thickness_m, ...
            options.closed_offset_sign);
    end
    segment_length = sqrt(sum(diff(profile, 1, 1).^2, 2));
    arc = [0; cumsum(segment_length)];
    normalized_arc = linspace(0, 1, ...
        options.meridian_segment_count + 1).';
    if strcmp(required_kind, 'open') && options.edge_grading_ratio > 1
        grading_coefficient = (options.edge_grading_ratio - 1) ./ ...
            (options.edge_grading_ratio + 1);
        normalized_arc = normalized_arc + grading_coefficient .* ...
            normalized_arc .* (1 - normalized_arc);
    end
    target_arc = arc(end) .* normalized_arc;
    if strcmp(required_kind, 'closed')
        rho_max = max(profile(:, 1));
        rim_tolerance = 1e-11 .* max(1, rho_max);
        rim_index = find(abs(profile(:, 1) - rho_max) <= rim_tolerance);
        arc_tolerance = 1e-12 .* max(1, arc(end));
        for index = reshape(rim_index, 1, [])
            if min(abs(target_arc - arc(index))) > arc_tolerance
                target_arc(end + 1, 1) = arc(index); %#ok<AGROW>
            end
        end
        target_arc = sort(target_arc);
    end
    profile = [interp1(arc, profile(:, 1), target_arc, 'linear'), ...
        interp1(arc, profile(:, 2), target_arc, 'linear')];
    profile(1, :) = input(1, :);
    if strcmp(required_kind, 'closed')
        profile(1, 1) = 0;
        profile(end, 1) = 0;
    else
        profile(end, :) = input(end, :);
    end
end

function closed = close_front_profile(front, thickness, offset_sign)
    delta = diff(front, 1, 1);
    tangent = zeros(size(front));
    tangent(1, :) = delta(1, :);
    tangent(end, :) = delta(end, :);
    tangent(2:(end - 1), :) = front(3:end, :) - front(1:(end - 2), :);
    tangent = bsxfun(@rdivide, tangent, sqrt(sum(tangent.^2, 2)));
    normal = [tangent(:, 2), -tangent(:, 1)];
    back = front + offset_sign .* thickness .* normal;
    back(:, 1) = max(back(:, 1), 0);
    back(1, 1) = 0;
    closed = [front; back(end, :); flipud(back(1:(end - 1), :))];
end

function topology = build_topology(profile, phi_count, required_kind)
    dphi = 2 .* pi ./ phi_count;
    edge = struct('length', {}, 'centroid', {}, 'area', {}, ...
        'opposite', {}, 'sign', {}, 'vertices', {}, ...
        'face_interval', {}, 'face_type', {}, 'face_sector', {});
    face = struct('interval', {}, 'type', {}, 'centroid', {}, ...
        'area', {}, 'normal', {}, 'vertices', {});
    interval_count = size(profile, 1) - 1;
    axis_tolerance = 1e-12 .* max(1, max(abs(profile(:))));
    periodic=strcmp(required_kind,'closed') && profile(1,1)>axis_tolerance && isequal(profile(1,:),profile(end,:));
    for interval = 1:interval_count
        inner_axis = profile(interval, 1) <= axis_tolerance;
        outer_axis = profile(interval + 1, 1) <= axis_tolerance;
        if inner_axis && outer_axis
            error('DRD:BoRMomAxisSegment', ...
                'A meridian segment may not lie on the axis.');
        end
        local_types = 1;
        if ~inner_axis && ~outer_axis, local_types = [1, 2]; end
        for type = local_types
            vertices = face_vertices(profile, interval, type, 0, dphi);
            [area, centroid, normal] = triangle_geometry(vertices);
            face(end + 1) = struct('interval', interval, 'type', type, ...
                'centroid', centroid, 'area', area, 'normal', normal, ...
                'vertices', vertices); %#ok<AGROW>
        end

        if inner_axis
            first = face_support(profile, interval, 1, 0, 3, dphi, 1);
            second = face_support(profile, interval, 1, -1, 2, dphi, -1);
            endpoints = [point_at(profile, interval, 0, dphi); ...
                point_at(profile, interval + 1, 0, dphi)];
        elseif outer_axis
            first = face_support(profile, interval, 1, 0, 3, dphi, 1);
            second = face_support(profile, interval, 1, -1, 1, dphi, -1);
            endpoints = [point_at(profile, interval, 0, dphi); ...
                point_at(profile, interval + 1, 0, dphi)];
        else
            first = face_support(profile, interval, 1, 0, 3, dphi, 1);
            second = face_support(profile, interval, 2, -1, 1, dphi, -1);
            endpoints = [point_at(profile, interval, 0, dphi); ...
                point_at(profile, interval + 1, 0, dphi)];
        end
        edge(end + 1) = make_edge(endpoints, first, second); %#ok<AGROW>

        if ~inner_axis && ~outer_axis
            first = face_support(profile, interval, 1, 0, 2, dphi, 1);
            second = face_support(profile, interval, 2, 0, 3, dphi, -1);
            endpoints = [point_at(profile, interval, 0, dphi); ...
                point_at(profile, interval + 1, 1, dphi)];
            edge(end + 1) = make_edge(endpoints, first, second); %#ok<AGROW>
        end

        if interval >= 2 || periodic
            if outer_axis
                first = face_support(profile, interval, 1, 0, 2, dphi, 1);
            else
                first = face_support(profile, interval, 2, 0, 2, dphi, 1);
            end
            second = face_support(profile, mod(interval-2,interval_count)+1, 1, 0, ...
                1, dphi, -1);
            endpoints = [point_at(profile, interval, 0, dphi); ...
                point_at(profile, interval, 1, dphi)];
            edge(end + 1) = make_edge(endpoints, first, second); %#ok<AGROW>
        end
    end
    if strcmp(required_kind, 'closed') && ~periodic && ...
            ~(profile(1, 1) <= axis_tolerance && profile(end, 1) <= axis_tolerance)
        error('DRD:BoRMomClosedProfile', 'Closed profiles must end on the axis.');
    end
    topology = pack_topology(profile, phi_count, edge, face, required_kind);
end

function support = face_support(profile, interval, type, sector, ...
        opposite_index, dphi, sign_value)
    vertices = face_vertices(profile, interval, type, sector, dphi);
    [area, centroid] = triangle_geometry(vertices);
    support = struct('centroid', centroid, 'area', area, ...
        'opposite', vertices(opposite_index, :), 'sign', sign_value, ...
        'vertices', vertices, 'face_interval', interval, ...
        'face_type', type, 'face_sector', sector);
end

function item = make_edge(endpoints, first, second)
    item = struct('length', norm(endpoints(2, :) - endpoints(1, :)), ...
        'centroid', [first.centroid; second.centroid], ...
        'area', [first.area, second.area], ...
        'opposite', [first.opposite; second.opposite], ...
        'sign', [first.sign, second.sign], ...
        'vertices', cat(3, first.vertices, second.vertices), ...
        'face_interval', [first.face_interval, second.face_interval], ...
        'face_type', [first.face_type, second.face_type], ...
        'face_sector', [first.face_sector, second.face_sector]);
end

function vertices = face_vertices(profile, interval, type, sector, dphi)
    inner_axis = profile(interval, 1) <= 1e-12 .* max(1, max(abs(profile(:))));
    outer_axis = profile(interval + 1, 1) <= 1e-12 .* max(1, max(abs(profile(:))));
    a = point_at(profile, interval, sector, dphi);
    b = point_at(profile, interval, sector + 1, dphi);
    c = point_at(profile, interval + 1, sector, dphi);
    d = point_at(profile, interval + 1, sector + 1, dphi);
    if inner_axis
        vertices = [a; c; d];
    elseif outer_axis
        vertices = [a; c; b];
    elseif type == 1
        vertices = [a; c; d];
    else
        vertices = [a; d; b];
    end
end

function point = point_at(profile, ring, sector, dphi)
    phi = sector .* dphi;
    point = [profile(ring, 1) .* cos(phi), ...
        profile(ring, 1) .* sin(phi), profile(ring, 2)];
end

function [area, centroid, normal] = triangle_geometry(vertices)
    vector = cross(vertices(2, :) - vertices(1, :), ...
        vertices(3, :) - vertices(1, :));
    area = 0.5 .* norm(vector);
    if area <= 0, error('DRD:BoRMomMesh', 'Degenerate modal triangle.'); end
    centroid = mean(vertices, 1);
    normal = vector ./ norm(vector);
end

function topology = pack_topology(profile, phi_count, edges, faces, kind)
    count = numel(edges);
    centroid = zeros(2 .* count, 3);
    opposite = zeros(2 .* count, 3);
    vertices = zeros(6 .* count, 3);
    area = zeros(count, 2); sign_value = zeros(count, 2);
    length_value = zeros(count, 1);
    face_interval = zeros(count, 2); face_type = zeros(count, 2);
    face_sector = zeros(count, 2);
    for index = 1:count
        rows = 2 .* (index - 1) + (1:2);
        centroid(rows, :) = edges(index).centroid;
        opposite(rows, :) = edges(index).opposite;
        area(index, :) = edges(index).area;
        sign_value(index, :) = edges(index).sign;
        length_value(index) = edges(index).length;
        face_interval(index, :) = edges(index).face_interval;
        face_type(index, :) = edges(index).face_type;
        face_sector(index, :) = edges(index).face_sector;
        for support = 1:2
            vertex_rows = 6 .* (index - 1) + ...
                3 .* (support - 1) + (1:3);
            vertices(vertex_rows, :) = edges(index).vertices(:, :, support);
        end
    end
    topology = struct('kind', ['bor_mom_', kind, '_modal_topology'], ...
        'profile', profile, 'phi_count', phi_count, ...
        'edge_count', count, 'edge_centroid', centroid, ...
        'edge_area', area, 'edge_opposite', opposite, ...
        'edge_support_sign', sign_value, 'edge_length', length_value, ...
        'edge_vertices', vertices, 'edge_face_interval', face_interval, ...
        'edge_face_type', face_type, 'edge_face_sector', face_sector, ...
        'faces', faces, 'surface_kind', kind);
end

function rhs = assemble_rhs(topology, physics, incident, modes, options)
    edge_count = topology.edge_count;
    rhs = complex(zeros(edge_count, numel(modes)));
    [unit_points, unit_weights] = unit_triangle_quadrature(options.quadrature_order);
    quadrature_count = size(unit_points, 1);
    support_count = 2 .* edge_count;
    all_points = zeros(quadrature_count .* support_count, 3);
    all_weighted_basis = zeros(quadrature_count .* support_count, 3);
    for sample = 1:options.rhs_phi_count
        alpha = 2 .* pi .* (sample - 1) ./ options.rhs_phi_count;
        ca = cos(alpha); sa = sin(alpha);
        for edge = 1:edge_count
            for support = 1:2
                rows = 6 .* (edge - 1) + 3 .* (support - 1) + (1:3);
                triangle = rotate_xyz(topology.edge_vertices(rows, :), ca, sa);
                opposite_row = 2 .* (edge - 1) + support;
                opposite = rotate_xyz(topology.edge_opposite(opposite_row, :), ca, sa);
                [points, weights] = map_triangle(unit_points, unit_weights, triangle);
                factor = topology.edge_support_sign(edge, support) .* ...
                    topology.edge_length(edge) ./ ...
                    (2 .* topology.edge_area(edge, support));
                basis = factor .* bsxfun(@minus, points, opposite);
                support_index = 2 .* (edge - 1) + support;
                sample_rows = quadrature_count .* (support_index - 1) + ...
                    (1:quadrature_count);
                all_points(sample_rows, :) = points;
                all_weighted_basis(sample_rows, :) = ...
                    bsxfun(@times, basis, weights);
            end
        end
        electric = incident_electric(incident, all_points, physics, ...
            options.time_convention);
        sample_integral = sum(all_weighted_basis .* electric, 2);
        support_integral = sum(reshape(sample_integral, ...
            quadrature_count, support_count), 1).';
        edge_value = -sum(reshape(support_integral, 2, edge_count), 1).';
        for mode_index = 1:numel(modes)
            rhs(:, mode_index) = rhs(:, mode_index) + ...
                exp(-1i .* modes(mode_index) .* alpha) .* edge_value;
        end
    end
    rhs = rhs ./ options.rhs_phi_count;
end

function [impedance, timing] = native_assemble( ...
        topology, physics, modes, options, kind)
    timing = struct('host_to_device_seconds', 0, 'kernel_seconds', 0, ...
        'device_to_host_seconds', 0, 'total_seconds', 0, ...
        'device_count', 0);
    [function_name, binary_file] = native_binary(kind);
    if drd_boc_closed.native('exists', 'backends/native_cpu/fp64_compat/bor_mom_modal_native/bor_mom_modal_native.m', binary_file, 'file') == 0
        error('DRD:BoRMomNativeMissing', ...
            ['The modal BoR native backend is not built. Run the build helper ', ...
             'in the corresponding solver folder: %s'], binary_file);
    end

    command = 'assemble';
    if strcmp(options.execution_backend, 'cuda')
        cuda_folder = drd_boc_closed.resource_path(fileparts(which('drd_boc_closed.backends.native_cpu.fp64_compat.bor_mom_modal_native.bor_mom_modal_native')), ...
            'native', 'build', 'cuda');
        cuda_library = drd_boc_closed.resource_path(cuda_folder, ...
            ['drd_bor_mom_', kind, '_cuda.dll']);
        if drd_boc_closed.native('exists', 'backends/native_cpu/fp64_compat/bor_mom_modal_native/bor_mom_modal_native.m', cuda_library, 'file') == 0
            error('DRD:BoRMomCudaNotBuilt', ...
                'CUDA backend is not built: %s', cuda_library);
        end
        previous_path = getenv('PATH');
        setenv('PATH', [cuda_folder, pathsep, previous_path]);
        cleanup = onCleanup(@() setenv('PATH', previous_path));
        command = 'assemble_cuda';
    end
    orders = [options.quadrature_order, options.near_quadrature_order, options.singular_quadrature_order];
    blocks = cell(3, 1);
    for i = 1:3
        [x, w] = gauss_interval(orders(i));
        blocks{i} = [repmat(i, orders(i), 1), x(:), w(:)];
    end
    arguments = {command, ...
        topology.edge_centroid, topology.edge_area, ...
        topology.edge_opposite, topology.edge_support_sign, ...
        topology.edge_length, topology.edge_vertices, ...
        physics.k, physics.omega, physics.mu0, topology.phi_count, ...
        modes(:), options.near_distance_ratio, options.native_threads, vertcat(blocks{:})};
    if strcmp(command, 'assemble_cuda')
        [impedance, raw_timing] = drd_boc_closed.native('call', 'backends/native_cpu/fp64_compat/bor_mom_modal_native/bor_mom_modal_native.m', function_name, arguments{:});
        timing.host_to_device_seconds = raw_timing(1);
        timing.kernel_seconds = raw_timing(2);
        timing.device_to_host_seconds = raw_timing(3);
        timing.total_seconds = raw_timing(4);
        timing.device_count = raw_timing(5);
    else
        impedance = drd_boc_closed.native('call', 'backends/native_cpu/fp64_compat/bor_mom_modal_native/bor_mom_modal_native.m', function_name, arguments{:});
    end
end

function [name, file] = native_binary(kind)
    folder = fileparts(which('drd_boc_closed.backends.native_cpu.fp64_compat.bor_mom_modal_native.bor_mom_modal_native'));
    if exist('OCTAVE_VERSION', 'builtin') ~= 0
        name = ['drd_bor_mom_', kind, '_oct'];
        build = drd_boc_closed.resource_path(folder, 'native', 'build', ...
            ['octave-', OCTAVE_VERSION]);
        file = drd_boc_closed.resource_path(build, [name, '.oct']);
    else
        name = ['drd_bor_mom_', kind, '_mex'];
        build = drd_boc_closed.resource_path(folder, 'native', 'build', 'matlab');
        file = drd_boc_closed.resource_path(build, [name, '.', mexext]);
    end
end

function surface = sample_modal_current_surface(topology, modes, coefficients, options)
    face_count = numel(topology.faces);
    mode_count = numel(modes);
    barycentric = [2 ./ 3, 1 ./ 6, 1 ./ 6; ...
        1 ./ 6, 2 ./ 3, 1 ./ 6; ...
        1 ./ 6, 1 ./ 6, 2 ./ 3];
    face_quadrature_count = size(barycentric, 1);
    representative_count = face_count .* face_quadrature_count;
    representative_position = zeros(representative_count, 3);
    representative_normal = zeros(representative_count, 3);
    representative_weight = zeros(representative_count, 1);
    representative_current = complex(zeros( ...
        representative_count, 3, mode_count));
    dphi = 2 .* pi ./ topology.phi_count;
    for face_index = 1:face_count
        target = topology.faces(face_index);
        for quadrature_index = 1:face_quadrature_count
            representative_index = face_quadrature_count .* ...
                (face_index - 1) + quadrature_index;
            point = barycentric(quadrature_index, :) * target.vertices;
            representative_position(representative_index, :) = point;
            representative_normal(representative_index, :) = target.normal;
            representative_weight(representative_index) = ...
                target.area ./ face_quadrature_count;
            for edge = find(any(topology.edge_face_interval==target.interval & topology.edge_face_type==target.type,2)).'
                for support = 1:2
                    if topology.edge_face_interval(edge, support) ~= ...
                            target.interval || ...
                            topology.edge_face_type(edge, support) ~= target.type
                        continue;
                    end
                    shift = -topology.edge_face_sector(edge, support);
                    alpha = shift .* dphi;
                    opposite_row = 2 .* (edge - 1) + support;
                    opposite = rotate_xyz( ...
                        topology.edge_opposite(opposite_row, :), ...
                        cos(alpha), sin(alpha));
                    factor = topology.edge_support_sign(edge, support) .* ...
                        topology.edge_length(edge) ./ ...
                        (2 .* topology.edge_area(edge, support));
                    basis = factor .* (point - opposite);
                    for mode_index = 1:mode_count
                        edge_coefficient = coefficients(edge, mode_index) .* ...
                            exp(1i .* modes(mode_index) .* alpha);
                        representative_current( ...
                            representative_index, :, mode_index) = ...
                            representative_current( ...
                            representative_index, :, mode_index) + ...
                            edge_coefficient .* basis;
                    end
                end
            end
        end
    end

    phi_count = options.synthesis_phi_count;
    sample_count = representative_count .* phi_count;
    position = zeros(sample_count, 3); normal = zeros(sample_count, 3);
    weight = zeros(sample_count, 1); radial_index = zeros(sample_count, 1);
    current = complex(zeros(sample_count, 3));
    cursor = 0;
    for representative_index = 1:representative_count
        point = representative_position(representative_index, :);
        rho = hypot(point(1), point(2));
        phi0 = atan2(point(2), point(1));
        normal0 = cylindrical_components( ...
            representative_normal(representative_index, :), phi0);
        modal0 = complex(zeros(mode_count, 3));
        for mode_index = 1:mode_count
            modal0(mode_index, :) = cylindrical_components( ...
                representative_current( ...
                representative_index, :, mode_index), phi0);
        end
        phi=(0:phi_count-1)'*(2*pi/phi_count);ct=cos(phi);st=sin(phi);
        rows=cursor+(1:phi_count);
        position(rows,:)=[rho*ct,rho*st,repmat(point(3),phi_count,1)];
        normal(rows,:)=[normal0(1)*ct-normal0(2)*st,normal0(1)*st+normal0(2)*ct,repmat(normal0(3),phi_count,1)];
        weight(rows)=topology.phi_count*representative_weight(representative_index)/phi_count;
        radial_index(rows)=representative_index;
        cylindrical=exp(1i*((phi-phi0)*modes(:).'))*modal0;
        current(rows,:)=[cylindrical(:,1).*ct-cylindrical(:,2).*st,cylindrical(:,1).*st+cylindrical(:,2).*ct,cylindrical(:,3)];
        cursor = cursor + phi_count;
    end
    surface = struct('kind', 'current_area', 'x_global', position, ...
        'normal_global', normal, 'integration_weight', weight, ...
        'radial_index', radial_index, ...
        'current', struct('j_xyz', current, ...
            'time_convention', options.time_convention), ...
        'frame_world_rotation', eye(3), ...
        'frame_world_translation', [0, 0, 0], ...
        'surface_kind', topology.surface_kind, ...
        'source', 'BoR-MoM modal generatrix RWG', ...
        'quadrature_rule', 'triangle degree-2 x periodic azimuth');
end

function result = farfield_request(solution, directions, request)
    validate_solution(solution);
    directions = normalize_rows(double(directions));
    [electric, magnetic] = integrate_modal_field(solution, directions, request, true);
    result = struct('kind', 'bor_mom_farfield', ...
        'direction_xyz', directions, 'E_far_xyz', electric, ...
        'H_far_xyz', magnetic, 'time_convention', solution.time_convention, ...
        'definition', 'E(r)=E_far*exp(+i*k*r)/r');
end

function result = field_request(solution, observations, request)
    validate_solution(solution);
    observations = double(observations);
    if size(observations, 2) ~= 3 || any(~isfinite(observations(:)))
        error('DRD:BoRMomField', 'Observation points must be finite N-by-3.');
    end
    [E, H] = integrate_modal_field(solution, observations, request, false);
    result = struct('kind', 'bor_mom_field', ...
        'observation_xyz_m', observations, 'E_xyz', E, 'H_xyz', H, ...
        'time_convention', solution.time_convention);
end

function [E, H] = integrate_modal_field(solution, targets, request, far)
    default_order = integer_option(solution.options, 'field_quadrature_order', 5, 2);
    order = integer_option(request, 'quadrature_order', default_order, 2);
    [u, w] = unit_triangle_quadrature(order);
    t = solution.topology; modes = solution.m_values(:);
    dphi = 2*pi/t.phi_count; nq = numel(w);
    E = complex(zeros(size(targets))); H = E;
    faces_per_block = max(1, floor(256/nq));
    for f0 = 1:faces_per_block:numel(t.faces)
        ids = f0:min(f0+faces_per_block-1, numel(t.faces)); nr = nq*numel(ids);
        xyz = zeros(nr,3); weights = zeros(nr,1); J = complex(zeros(nr,3,numel(modes)));
        for f = 1:numel(ids)
            face = t.faces(ids(f)); rows = (f-1)*nq+(1:nq);
            [points, area] = map_triangle(u, w, face.vertices);
            xyz(rows,:) = points; weights(rows) = area;
            [edges, sides] = find(t.edge_face_interval == face.interval & t.edge_face_type == face.type);
            for j = 1:numel(edges)
                e = edges(j); s = sides(j); alpha = -dphi*t.edge_face_sector(e,s);
                opposite = rotate_xyz(t.edge_opposite(2*e-2+s,:), cos(alpha), sin(alpha));
                basis = (points-opposite) * (t.edge_support_sign(e,s)*t.edge_length(e)/(2*t.edge_area(e,s)));
                amplitude = solution.modal_coefficients(e,:) .* exp(1i*alpha*modes.');
                J(rows,:,:) = J(rows,:,:) + bsxfun(@times, basis, reshape(amplitude,1,1,[]));
            end
        end
        % Rotate the actual facet nodes, not points on the exported current rings.
        tile = max(1, floor(4096/nr));
        for s0 = 0:tile:t.phi_count-1
            a = dphi*(s0:min(s0+tile-1,t.phi_count-1)); c = cos(a); s = sin(a);
            x = xyz(:,1)*c-xyz(:,2)*s; y = xyz(:,1)*s+xyz(:,2)*c;
            pts = [x(:), y(:), repmat(xyz(:,3),numel(a),1)];
            phase = exp(1i*modes*a);
            jx = reshape(J(:,1,:),nr,[])*phase; jy = reshape(J(:,2,:),nr,[])*phase;
            jz = reshape(J(:,3,:),nr,[])*phase;
            tx = jx.*c-jy.*s; ty = jx.*s+jy.*c;
            current = [tx(:),ty(:),jz(:)]; area = repmat(weights,numel(a),1);
            if far
                weighted = bsxfun(@times, current, area);
                % Bound the phase matrix also when evaluating a large angular grid.
                chunk = max(1, floor(524288/size(pts,1)));
                for t0 = 1:chunk:size(targets,1)
                    idx = t0:min(t0+chunk-1,size(targets,1));
                    E(idx,:) = E(idx,:) + exp(-1i*solution.physics.k*(targets(idx,:)*pts.'))*weighted;
                end
            else
                [e, h] = direct_fields(targets, pts, current, area, solution.physics);
                E = E+e; H = H+h;
            end
        end
    end
    if far
        E = 1i*solution.physics.k*solution.physics.eta/(4*pi) * (E-targets.*sum(targets.*E,2));
        H = cross(targets,E,2)/solution.physics.eta;
    end
end

function [E, H] = direct_fields(observation, source, current, weight, physics)
    E = complex(zeros(size(observation))); H = complex(zeros(size(observation)));
    weighted_current = bsxfun(@times, current, weight);
    for row = 1:size(observation, 1)
        delta = bsxfun(@minus, observation(row, :), source);
        distance = sqrt(sum(delta.^2, 2));
        if any(distance <= 0)
            error('DRD:BoRMomFieldOnSurface', ...
                'Field points may not lie on the source surface.');
        end
        direction = bsxfun(@rdivide, delta, distance);
        phase = exp(1i .* physics.k .* distance) ./ (4 .* pi);
        G = phase ./ distance;
        G1 = phase .* (-1 ./ distance.^2 + 1i .* physics.k ./ distance);
        G2 = phase .* (2 ./ distance.^3 - 2i .* physics.k ./ ...
            distance.^2 - physics.k.^2 ./ distance);
        gradient = bsxfun(@times, direction, G1);
        H(row, :) = sum(cross(gradient, weighted_current, 2), 1);
        radial_current = sum(direction .* weighted_current, 2);
        hessian = bsxfun(@times, direction, G2 .* radial_current) + ...
            bsxfun(@times, weighted_current - ...
            bsxfun(@times, direction, radial_current), G1 ./ distance);
        dyadic = bsxfun(@times, weighted_current, G) + ...
            hessian ./ physics.k.^2;
        E(row, :) = 1i .* physics.omega .* physics.mu0 .* sum(dyadic, 1);
    end
end

function electric = incident_electric(incident, points, physics, convention)
    if ~isstruct(incident) || ~isfield(incident, 'type')
        error('DRD:BoRMomIncident', 'incident requires a type.');
    end
    kind = lower(char(incident.type));
    if strcmp(kind, 'plane_wave')
        require_fields(incident, {'direction_xyz', 'polarization_xyz'});
        direction = normalize_rows(double(incident.direction_xyz));
        polarization = complex(double(incident.polarization_xyz(:).'));
        polarization = polarization - direction .* ...
            sum(conj(direction) .* polarization);
        amplitude = 1;
        if isfield(incident, 'amplitude'), amplitude = incident.amplitude; end
        sign_value = 1;
        if strcmp(convention, 'exp(+iwt)'), sign_value = -1; end
        phase = exp(sign_value .* 1i .* physics.k .* (points * direction.'));
        electric = bsxfun(@times, phase, amplitude .* polarization);
    elseif strcmp(kind, 'callback')
        if ~isfield(incident, 'evaluate_e') || ...
                ~isa(incident.evaluate_e, 'function_handle')
            error('DRD:BoRMomIncident', ...
                'Callback incident requires evaluate_e(points).');
        end
        electric = incident.evaluate_e(points);
        if ~isequal(size(electric), size(points))
            error('DRD:BoRMomIncident', ...
                'Incident callback must return N-by-3 E data.');
        end
    else
        error('DRD:BoRMomIncident', 'Unsupported incident type: %s.', kind);
    end
end

function rotated = rotate_xyz(value, cosine, sine)
    rotated = [cosine .* value(:, 1) - sine .* value(:, 2), ...
        sine .* value(:, 1) + cosine .* value(:, 2), value(:, 3)];
end

function cylindrical = cylindrical_components(cartesian, phi)
    cylindrical = [cartesian(1) .* cos(phi) + cartesian(2) .* sin(phi), ...
        -cartesian(1) .* sin(phi) + cartesian(2) .* cos(phi), cartesian(3)];
end

function cartesian = cartesian_components(cylindrical, phi)
    cartesian = [cylindrical(1) .* cos(phi) - cylindrical(2) .* sin(phi), ...
        cylindrical(1) .* sin(phi) + cylindrical(2) .* cos(phi), cylindrical(3)];
end

function [points, weights] = unit_triangle_quadrature(order)
    [u, wu] = gauss_interval(order); [v, wv] = gauss_interval(order);
    [U, V] = ndgrid(u, v); [WU, WV] = ndgrid(wu, wv);
    points = [U(:), (1 - U(:)) .* V(:)];
    weights = WU(:) .* WV(:) .* (1 - U(:));
end

function [points, weights] = map_triangle(unit_points, unit_weights, triangle)
    e1 = triangle(2, :) - triangle(1, :);
    e2 = triangle(3, :) - triangle(1, :);
    points = bsxfun(@plus, triangle(1, :), ...
        bsxfun(@times, unit_points(:, 1), e1) + ...
        bsxfun(@times, unit_points(:, 2), e2));
    weights = unit_weights .* norm(cross(e1, e2));
end

function [nodes, weights] = gauss_interval(order)
    index = (1:(order - 1)).';
    beta = index ./ sqrt(4 .* index.^2 - 1);
    matrix = diag(beta, 1) + diag(beta, -1);
    [vectors, values] = eig(matrix);
    nodes = (diag(values) + 1) ./ 2;
    weights = vectors(1, :).^2;
    [nodes, permutation] = sort(nodes);
    weights = weights(permutation).';
end

function physics = make_physics(frequency_hz)
    physics.eps0 = 8.854187818814e-12;
    physics.mu0 = 1.2566370612720e-6;
    physics.c = 1 ./ sqrt(physics.eps0 .* physics.mu0);
    physics.frequency_hz = frequency_hz;
    physics.omega = 2 .* pi .* frequency_hz;
    physics.k = physics.omega ./ physics.c;
    physics.eta = sqrt(physics.mu0 ./ physics.eps0);
    physics.lambda_m = physics.c ./ frequency_hz;
end

function modes = validate_modes(modes, phi_count)
    modes = unique(double(modes(:).'), 'stable');
    if isempty(modes) || any(~isfinite(modes)) || any(modes ~= round(modes)) || ...
            any(abs(modes) > floor((phi_count - 1) ./ 2))
        error('DRD:BoRMomModes', 'Invalid or unresolved azimuthal modes.');
    end
end

function value = normalize_rows(value)
    if isvector(value) && numel(value) == 3, value = value(:).'; end
    if size(value, 2) ~= 3 || any(~isfinite(value(:)))
        error('DRD:BoRMomVector', 'Direction data must be finite N-by-3.');
    end
    lengths = sqrt(sum(abs(value).^2, 2));
    if any(lengths <= 0), error('DRD:BoRMomVector', 'Directions must be nonzero.'); end
    value = bsxfun(@rdivide, value, lengths);
end

function validate_solution(solution)
    required = {'solver_backend', 'current_surface', 'physics', 'time_convention'};
    if ~isstruct(solution) || ~all(isfield(solution, required)) || ...
            ~strcmp(solution.solver_backend, 'modal_native')
        error('DRD:BoRMomSolution', 'A modal_native BoR-MoM solution is required.');
    end
end

function require_fields(value, names)
    for index = 1:numel(names)
        if ~isfield(value, names{index})
            error('DRD:BoRMomRequest', 'Request requires %s.', names{index});
        end
    end
end

function value = text_option(input, name, fallback)
    if isfield(input, name), value = char(input.(name)); else, value = fallback; end
end

function value = numeric_option(input, name, fallback)
    if isfield(input, name), value = double(input.(name)); else, value = fallback; end
end

function value = scalar_option(input, name, fallback)
    value = numeric_option(input, name, fallback);
    if ~isscalar(value) || ~isfinite(value)
        error('DRD:BoRMomOption', '%s must be a finite scalar.', name);
    end
end

function value = integer_option(input, name, fallback, minimum)
    value = scalar_option(input, name, fallback);
    if value ~= round(value) || value < minimum
        error('DRD:BoRMomOption', '%s must be an integer >= %d.', name, minimum);
    end
end

function [combined,profiles]=cluster_geometry(request,options,kind)
parts=cell(size(request.members));profiles=parts;
for i=1:numel(parts)
    m=request.members{i};r=request;r.meridian_rho_z_m=m.profile_rho_z_m;
    if isfield(m,'options'),for f=fieldnames(m.options).',r.(f{1})=m.options.(f{1});end,end
    local=normalize_options(r,kind,request.wavelength_m);
    p=prepare_profile(r.meridian_rho_z_m,local,kind);
    p(:,2)=p(:,2)*m.axis_sign+m.shift;
    if m.axis_sign<0 && strcmp(kind,'closed'),p=flipud(p);end
    profiles{i}=p;parts{i}=build_topology(p,options.phi_count,kind);
end
drd_boc_closed_geometry.check_clearance(profiles,kind);
combined=drd_boc_closed_geometry.join_mesh(parts,true);
combined.profiles=profiles;combined.member_ids=cellfun(@(m)m.id,request.members,'UniformOutput',false);
end
