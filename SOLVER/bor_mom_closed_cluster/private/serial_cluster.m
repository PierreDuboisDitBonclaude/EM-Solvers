function result = serial_cluster(request, required_kind)
%CORE Self-contained dense modal RWG BoR-MoM implementation.

    if nargin < 2, required_kind = 'open'; end
    if ~isstruct(request), error('bor_mom_closed_pec:Request', 'Request must be a struct.'); end
    operation = lower(text_option(request, 'operation', 'solve'));
    switch operation
        case 'solve'
            result = solve_request(request, required_kind);
        case 'farfield'
            require_fields(request, {'solution', 'direction_xyz'});
            result = farfield_request(request.solution, request.direction_xyz, request);
        case 'field'
            require_fields(request, {'solution', 'observation_xyz_m'});
            result = field_request(request.solution, request.observation_xyz_m, request);
        case 'currents'
            require_fields(request, {'solution'});
            result = current_surface_request(request.solution, request);
        case 'mesh'
            require_fields(request, {'meridian_rho_z_m'});
            options = normalize_options(request, required_kind);
            [result,profiles]=cluster_geometry(request,options,required_kind);
        otherwise
            error('bor_mom_closed_pec:Operation', 'Unknown BoR-MoM operation: %s.', operation);
    end
end

function solution = solve_request(request, required_kind)
    require_fields(request, {'phys', 'meridian_rho_z_m', 'incident'});
    physics = normalize_physics(request.phys);
    frequency_hz = physics.frequency_hz;
    if ~isscalar(frequency_hz) || ~isfinite(frequency_hz) || frequency_hz <= 0
        error('bor_mom_closed_pec:Frequency', 'frequency_hz must be a positive scalar.');
    end
    options = normalize_options(request, required_kind);
    [mesh,profiles]=cluster_geometry(request,options,required_kind);
    modes = validate_modes(options.m_values, options.phi_count);
    started = tic;
    [Z, V, assembly] = assemble_modal_system(mesh, physics, request.incident, modes, options);
    modal_coefficients = complex(zeros(mesh.orbit_count, numel(modes)));
    residual = zeros(numel(modes), 1);
    condition_estimate = zeros(numel(modes), 1);
    for mode_index = 1:numel(modes)
        matrix = Z(:, :, mode_index);
        rhs = V(:, mode_index);
        if isempty(matrix)
            coefficients = complex(zeros(0, 1));
            condition_estimate(mode_index) = 1;
        else
            condition_estimate(mode_index) = rcond(matrix);
            if strcmp(request.precision,'fp64_scaled')
                coefficients=drd_boc_closed_geometry.equilibrated_solve(matrix,rhs);
            elseif strcmp(request.precision,'fp64_compat')
                coefficients=matrix \ rhs;
            else
                coefficients=complex(zeros(size(rhs))); % All modes solved together below.
            end
        end
        modal_coefficients(:, mode_index) = coefficients;
        residual(mode_index) = norm(matrix * coefficients - rhs) ./ max(norm(rhs), realmin);
    end
    components=[];detail=[];
    if any(strcmp(request.precision,{'double_double','quad_double','mpfr'}))
        if strcmp(request.precision,'mpfr'),fn=@drd_boc_closed.backends.native_cpu.mpfr.bor_closed_mpfr_native;
        else,fn=@drd_boc_closed.backends.native_cpu.quad_double.bor_closed_qd_native;end
        [modal_coefficients,components,residual,detail]=fn(Z,V,request.precision,request);
    end
    edge_coefficients = reconstruct_edge_coefficients(mesh, modes, modal_coefficients);
    face_current = sample_face_currents(mesh, edge_coefficients);
    solution = struct();
    solution.kind = ['bor_mom_', required_kind, '_cluster_solution'];
    solution.schema_version = 1;
    solution.formulation = 'EFIE-RWG-Galerkin';
    solution.surface_kind = required_kind;
    solution.frequency_hz = frequency_hz;
    solution.physics = physics;
    solution.time_convention = options.time_convention;
    solution.member_profiles = profiles;
    solution.options = options;
    solution.m_values = modes;
    solution.mesh = mesh;
    solution.modal_impedance = Z;
    solution.modal_rhs = V;
    if ~isempty(components),solution.modal_coefficients_precision_components=components;end
    solution.modal_coefficients = modal_coefficients;
    solution.edge_coefficients = edge_coefficients;
    solution.face_current_xyz = face_current;
    solution.current_surface = sample_current_surface(mesh, edge_coefficients, ...
        options.field_quadrature_order, options.time_convention);
    solution.diagnostics = struct( ...
        'linear_solve_detail', detail, ...
        'modal_relative_residual', residual, ...
        'modal_reciprocal_condition_estimate', condition_estimate, ...
        'minimum_reciprocal_condition_estimate', min(condition_estimate), ...
        'assembly', assembly, 'elapsed_seconds', toc(started), ...
        'boundary_edge_count', mesh.boundary_edge_count, ...
        'unknown_count_full', mesh.basis_count, ...
        'unknown_count_per_mode', mesh.orbit_count, ...
        'mode_count', numel(modes));
end

function options = normalize_options(request, required_kind)
    options = struct();
    options.surface_kind = required_kind;
    if isfield(request,'meridian_rho_z_m') && all(request.meridian_rho_z_m(:,1)>0)
        options.closed_thickness_m=scalar_option(request,'closed_thickness_m',0.001);
        options.closed_offset_sign=scalar_option(request,'closed_offset_sign',1);
    end
    options.phi_count = integer_option(request, 'phi_count', 16, 6);
    options.m_values = numeric_option(request, 'm_values', [-1, 1]);
    options.profile_subdivisions = numeric_option(request, 'profile_subdivisions', 1);
    options.edge_grading_power = scalar_option(request, 'edge_grading_power', 2.5);
    options.quadrature_order = integer_option(request, 'quadrature_order', 4, 2);
    options.near_quadrature_order = integer_option(request, 'near_quadrature_order', 7, 3);
    options.singular_quadrature_order = integer_option(request, 'singular_quadrature_order', 8, 3);
    options.field_quadrature_order = integer_option(request, 'field_quadrature_order', 5, 2);
    options.near_distance_ratio = scalar_option(request, 'near_distance_ratio', 1.5);
    options.time_convention = text_option(request, 'time_convention', 'exp(-iwt)');
    options.progress = logical_option(request, 'progress', false);
    if ~any(strcmp(options.time_convention, {'exp(-iwt)', 'exp(+iwt)'}))
        error('bor_mom_closed_pec:Time', 'time_convention must be exp(-iwt) or exp(+iwt).');
    end
    if options.edge_grading_power < 1 || options.near_distance_ratio <= 0
        error('bor_mom_closed_pec:Options', 'Invalid edge grading or near-distance option.');
    end
end

function profile = prepare_profile(input, options, required_kind)
    profile = double(input);
    if size(profile, 2) ~= 2 || size(profile, 1) < 2 || ...
            any(~isfinite(profile(:))) || any(profile(:, 1) < 0)
        error('bor_mom_closed_pec:Profile', 'meridian_rho_z_m must be finite N-by-2 data with rho >= 0.');
    end
    scale = max(1, max(abs(profile(:))));
    tolerance = 1e-12 .* scale;
    if any(sqrt(sum(diff(profile, 1, 1).^2, 2)) <= tolerance)
        error('bor_mom_closed_pec:Profile', 'Consecutive meridian points must be distinct.');
    end
    periodic=strcmp(required_kind,'closed') && all(profile(:,1)>tolerance);
    subdivisions = options.profile_subdivisions(:);
    if periodic
        nfront=size(profile,1)-1;
        [profile,index]=drd_boc_closed.annular_profile(profile,options);
        if ~isscalar(subdivisions) && numel(subdivisions)==nfront && ~isempty(index)
            front_counts=subdivisions;subdivisions=ones(size(index));
            subdivisions(index>0)=front_counts(index(index>0));
        end
    end
    segment_count = size(profile, 1) - 1;
    if isscalar(subdivisions), subdivisions = repmat(subdivisions, segment_count, 1); end
    if numel(subdivisions) ~= segment_count || any(~isfinite(subdivisions)) || ...
            any(subdivisions < 1) || any(subdivisions ~= round(subdivisions))
        error('bor_mom_closed_pec:Profile', 'profile_subdivisions must be positive integer data per segment.');
    end
    if strcmp(required_kind, 'closed') && ~periodic && ...
            ~(profile(1, 1) <= tolerance && profile(end, 1) <= tolerance)
        error('bor_mom_closed_pec:ClosedProfile', ...
            'A closed simply connected BoR profile must terminate on the axis at both ends.');
    end
    output = zeros(sum(subdivisions) + 1, 2);
    cursor = 1;
    output(cursor, :) = profile(1, :);
    for segment = 1:segment_count
        count = subdivisions(segment);
        t = (1:count).' ./ count;
        start_is_edge = strcmp(required_kind, 'open') && segment == 1 && profile(1, 1) > tolerance;
        end_is_edge = strcmp(required_kind, 'open') && segment == segment_count && profile(end, 1) > tolerance;
        if start_is_edge && end_is_edge
            t = 0.5 .* (1 - cos(pi .* t));
        elseif start_is_edge
            t = t .^ options.edge_grading_power;
        elseif end_is_edge
            t = 1 - (1 - t) .^ options.edge_grading_power;
        end
        rows = cursor + (1:count);
        output(rows, :) = bsxfun(@plus, profile(segment, :), ...
            bsxfun(@times, t, profile(segment + 1, :) - profile(segment, :)));
        cursor = cursor + count;
    end
    profile = output;
    if periodic,profile(end,:)=profile(1,:);end
end

function mesh = build_rwg_mesh(profile, phi_count, required_kind)
    scale = max(1, max(abs(profile(:))));
    axis_tolerance = 1e-12 .* scale;
    ring_count = size(profile, 1);
    vertex_lookup = zeros(ring_count, phi_count);
    vertices = zeros(sum(profile(:, 1) > axis_tolerance) .* phi_count + ...
        sum(profile(:, 1) <= axis_tolerance), 3);
    vertex_ring = zeros(size(vertices, 1), 1);
    vertex_sector = -ones(size(vertices, 1), 1);
    cursor = 0;
    periodic=strcmp(required_kind,'closed') && profile(1,1)>axis_tolerance && isequal(profile(1,:),profile(end,:));
    for ring = 1:ring_count
        if periodic && ring==ring_count,vertex_lookup(ring,:)=vertex_lookup(1,:);continue;end
        rho = profile(ring, 1); z = profile(ring, 2);
        if rho <= axis_tolerance
            cursor = cursor + 1;
            vertices(cursor, :) = [0, 0, z];
            vertex_ring(cursor) = ring;
            vertex_lookup(ring, :) = cursor;
        else
            sectors = (0:(phi_count - 1)).';
            phi = 2 .* pi .* sectors ./ phi_count;
            rows = cursor + (1:phi_count);
            vertices(rows, :) = [rho .* cos(phi), rho .* sin(phi), repmat(z, phi_count, 1)];
            vertex_ring(rows) = ring;
            vertex_sector(rows) = sectors;
            vertex_lookup(ring, :) = rows;
            cursor = cursor + phi_count;
        end
    end
    vertices = vertices(1:cursor, :);
    vertex_ring = vertex_ring(1:cursor);
    vertex_sector = vertex_sector(1:cursor);
    faces = zeros(2 .* (ring_count - 1) .* phi_count, 3);
    face_cursor = 0;
    for ring = 1:(ring_count - 1)
        first_axis = profile(ring, 1) <= axis_tolerance;
        second_axis = profile(ring + 1, 1) <= axis_tolerance;
        if first_axis && second_axis
            error('bor_mom_closed_pec:AxisSegment', 'A meridian segment may not lie on the revolution axis.');
        end
        for sector = 1:phi_count
            next = mod(sector, phi_count) + 1;
            a = vertex_lookup(ring, sector);
            b = vertex_lookup(ring, next);
            c = vertex_lookup(ring + 1, sector);
            d = vertex_lookup(ring + 1, next);
            if first_axis
                face_cursor = face_cursor + 1;
                faces(face_cursor, :) = [a, c, d];
            elseif second_axis
                face_cursor = face_cursor + 1;
                faces(face_cursor, :) = [a, c, b];
            else
                face_cursor = face_cursor + 1;
                faces(face_cursor, :) = [a, c, d];
                face_cursor = face_cursor + 1;
                faces(face_cursor, :) = [a, d, b];
            end
        end
    end
    faces = faces(1:face_cursor, :);
    [face_area, face_centroid] = face_geometry(vertices, faces);
    if any(face_area <= axis_tolerance.^2)
        error('bor_mom_closed_pec:Mesh', 'The revolved mesh contains a degenerate triangle.');
    end
    [basis, boundary_count, rotation] = build_rwg_edges(vertices, faces, ...
        face_area, vertex_lookup, vertex_ring, vertex_sector, phi_count);
    if strcmp(required_kind, 'closed') && boundary_count ~= 0
        error('bor_mom_closed_pec:ClosedMesh', 'Closed BoR mesh unexpectedly has %d boundary edges.', boundary_count);
    elseif strcmp(required_kind, 'open') && boundary_count == 0
        error('bor_mom_closed_pec:OpenMesh', 'Open BoR mesh has no physical boundary edge.');
    end
    orbits = build_edge_orbits(basis, rotation, phi_count);
    mesh = struct('vertices', vertices, 'faces', faces, ...
        'face_area', face_area, 'face_centroid', face_centroid, ...
        'basis', basis, 'basis_count', numel(basis), ...
        'boundary_edge_count', boundary_count, ...
        'phi_count', phi_count, 'orbit_edge_index', orbits.edge_index, ...
        'orbit_basis_sign', orbits.basis_sign, ...
        'orbit_count', size(orbits.edge_index, 1), ...
        'representative_edge', orbits.edge_index(:, 1), ...
        'surface_kind', required_kind);
end

function [area, centroid] = face_geometry(vertices, faces)
    a = vertices(faces(:, 1), :); b = vertices(faces(:, 2), :); c = vertices(faces(:, 3), :);
    area = 0.5 .* sqrt(sum(cross(b - a, c - a, 2).^2, 2));
    centroid = (a + b + c) ./ 3;
end

function [basis, boundary_count, rotation] = build_rwg_edges(vertices, faces, ...
        face_area, vertex_lookup, vertex_ring, vertex_sector, phi_count)
    face_count = size(faces, 1);
    directed = [faces(:, [1, 2]); faces(:, [2, 3]); faces(:, [3, 1])];
    owner = repmat((1:face_count).', 3, 1);
    canonical = sort(directed, 2);
    [unique_edges, ~, map] = unique(canonical, 'rows');
    adjacency = accumarray(map, owner, [], @(x) {x});
    boundary_count = sum(cellfun(@numel, adjacency) == 1);
    interior = find(cellfun(@numel, adjacency) == 2);
    basis = repmat(struct('vertices', [], 'faces', [], 'opposite', [], ...
        'support_sign', [], 'length', 0), numel(interior), 1);
    edge_to_basis = sparse(size(vertices, 1), size(vertices, 1));
    for index = 1:numel(interior)
        edge_id = interior(index);
        edge_vertices = unique_edges(edge_id, :);
        adjacent_faces = adjacency{edge_id};
        plus = 0; minus = 0;
        for local = 1:2
            face_id = adjacent_faces(local);
            face = faces(face_id, :);
            if face_has_directed_edge(face, edge_vertices(1), edge_vertices(2))
                plus = face_id;
            else
                minus = face_id;
            end
        end
        if plus == 0 || minus == 0
            error('bor_mom_closed_pec:Orientation', 'Surface triangles are not consistently oriented.');
        end
        basis(index).vertices = edge_vertices;
        basis(index).faces = [plus, minus];
        basis(index).opposite = [opposite_vertex(faces(plus, :), edge_vertices), ...
            opposite_vertex(faces(minus, :), edge_vertices)];
        basis(index).support_sign = [1, -1];
        basis(index).length = norm(vertices(edge_vertices(2), :) - vertices(edge_vertices(1), :));
        edge_to_basis(edge_vertices(1), edge_vertices(2)) = index;
    end
    rotate_vertex = zeros(size(vertices, 1), 1);
    for vertex = 1:size(vertices, 1)
        ring = vertex_ring(vertex); sector = vertex_sector(vertex);
        if sector < 0
            rotate_vertex(vertex) = vertex;
        else
            rotate_vertex(vertex) = vertex_lookup(ring, mod(sector + 1, phi_count) + 1);
        end
    end
    rotation.edge_index = zeros(numel(basis), 1);
    rotation.sign = zeros(numel(basis), 1);
    for edge = 1:numel(basis)
        oriented = basis(edge).vertices;
        rotated = rotate_vertex(oriented);
        canonical_rotated = sort(rotated);
        target = full(edge_to_basis(canonical_rotated(1), canonical_rotated(2)));
        if target == 0, error('bor_mom_closed_pec:Orbit', 'Rotated RWG edge was not found.'); end
        rotation.edge_index(edge) = target;
        rotation.sign(edge) = 1;
        if any(rotated(:).' ~= basis(target).vertices)
            rotation.sign(edge) = -1;
        end
    end
    for face = 1:face_count
        if face_area(face) <= 0, error('bor_mom_closed_pec:Mesh', 'Invalid face area.'); end
    end
end

function yes = face_has_directed_edge(face, first, second)
    yes = false;
    for index = 1:3
        if face(index) == first && face(mod(index, 3) + 1) == second
            yes = true; return;
        end
    end
end

function value = opposite_vertex(face, edge_vertices)
    value = face(~ismember(face, edge_vertices));
    if numel(value) ~= 1, error('bor_mom_closed_pec:Mesh', 'Invalid RWG support triangle.'); end
end

function orbits = build_edge_orbits(basis, rotation, phi_count)
    visited = false(numel(basis), 1);
    edge_index = zeros(0, phi_count);
    basis_sign = zeros(0, phi_count);
    for start = 1:numel(basis)
        if visited(start), continue; end
        row = size(edge_index, 1) + 1;
        edge = start; accumulated = 1;
        for sector = 1:phi_count
            if visited(edge) && sector < phi_count
                error('bor_mom_closed_pec:Orbit', 'RWG orbit closed before one full revolution.');
            end
            edge_index(row, sector) = edge;
            basis_sign(row, sector) = accumulated;
            visited(edge) = true;
            accumulated = accumulated .* rotation.sign(edge);
            edge = rotation.edge_index(edge);
        end
        if edge ~= start || accumulated ~= 1
            error('bor_mom_closed_pec:Orbit', 'RWG orbit does not close consistently.');
        end
    end
    if ~all(visited), error('bor_mom_closed_pec:Orbit', 'Not all RWG edges belong to an orbit.'); end
    orbits = struct('edge_index', edge_index, 'basis_sign', basis_sign);
end

function [Z, V, detail] = assemble_modal_system(mesh, physics, incident, modes, options)
    orbit_count = mesh.orbit_count; mode_count = numel(modes);
    Z = complex(zeros(orbit_count, orbit_count, mode_count));
    V = assemble_modal_rhs(mesh, physics, incident, modes, options);
    test_edges = mesh.representative_edge;
    test_faces = edge_face_set(mesh.basis, test_edges);
    started = tic;
    for sector = 1:mesh.phi_count
        source_edges = mesh.orbit_edge_index(:, sector);
        source_faces = edge_face_set(mesh.basis, source_edges);
        cache = build_pair_cache(mesh, test_faces, source_faces, physics, options);
        block = complex(zeros(orbit_count, orbit_count));
        for test = 1:orbit_count
            for source = 1:orbit_count
                block(test, source) = edge_impedance(mesh, test_edges(test), ...
                    source_edges(source), cache, physics, options);
            end
        end
        block = bsxfun(@times, block, mesh.orbit_basis_sign(:, sector).');
        phi = 2 .* pi .* (sector - 1) ./ mesh.phi_count;
        for mode_index = 1:mode_count
            Z(:, :, mode_index) = Z(:, :, mode_index) + ...
                exp(1i .* modes(mode_index) .* phi) .* block;
        end
        if options.progress
            fprintf('BoR-MoM assembly sector %d/%d\n', sector, mesh.phi_count);
        end
    end
    reciprocity = zeros(mode_count, 1);
    for mode_index = 1:mode_count
        opposite = find(modes == -modes(mode_index), 1);
        if ~isempty(opposite)
            reciprocity(mode_index) = norm(Z(:, :, mode_index) - ...
                Z(:, :, opposite).', 'fro') ./ max(norm(Z(:, :, mode_index), 'fro'), realmin);
        else
            reciprocity(mode_index) = NaN;
        end
    end
    detail = struct('elapsed_seconds', toc(started), ...
        'sector_count', mesh.phi_count, 'mode_values', modes, ...
        'quadrature_order', options.quadrature_order, ...
        'near_quadrature_order', options.near_quadrature_order, ...
        'singular_quadrature_order', options.singular_quadrature_order, ...
        'modal_reciprocity_residual', reciprocity, ...
        'singular_rule', 'source-centred Duffy triangle split');
end

function V = assemble_modal_rhs(mesh, physics, incident, modes, options)
    edge_rhs = complex(zeros(mesh.basis_count, 1));
    face_count = size(mesh.faces, 1);
    electric_integral = complex(zeros(face_count, 3));
    position_dot_electric = complex(zeros(face_count, 1));
    [reference_points, reference_weights] = unit_triangle_quadrature(options.quadrature_order);
    for face = 1:face_count
        triangle = mesh.vertices(mesh.faces(face, :), :);
        [points, weights] = map_triangle(reference_points, reference_weights, triangle);
        electric = incident_electric(incident, points, physics, options.time_convention);
        electric_integral(face, :) = sum(bsxfun(@times, electric, weights), 1);
        position_dot_electric(face) = sum(weights .* sum(points .* electric, 2));
    end
    for edge = 1:mesh.basis_count
        value = 0;
        item = mesh.basis(edge);
        for support = 1:2
            face = item.faces(support); opposite = mesh.vertices(item.opposite(support), :);
            alpha = item.support_sign(support) .* item.length ./ (2 .* mesh.face_area(face));
            value = value + alpha .* (position_dot_electric(face) - ...
                sum(opposite .* electric_integral(face, :)));
        end
        edge_rhs(edge) = -value;
    end
    V = complex(zeros(mesh.orbit_count, numel(modes)));
    for orbit = 1:mesh.orbit_count
        for mode_index = 1:numel(modes)
            value = 0;
            for sector = 1:mesh.phi_count
                phi = 2 .* pi .* (sector - 1) ./ mesh.phi_count;
                edge = mesh.orbit_edge_index(orbit, sector);
                value = value + mesh.orbit_basis_sign(orbit, sector) .* ...
                    exp(-1i .* modes(mode_index) .* phi) .* edge_rhs(edge);
            end
            V(orbit, mode_index) = value ./ mesh.phi_count;
        end
    end
end

function faces = edge_face_set(basis, edges)
    values = zeros(2 .* numel(edges), 1);
    for index = 1:numel(edges), values(2 .* index + (-1:0)) = basis(edges(index)).faces; end
    faces = unique(values);
end

function cache = build_pair_cache(mesh, test_faces, source_faces, physics, options)
    test_lookup = zeros(size(mesh.faces, 1), 1); test_lookup(test_faces) = 1:numel(test_faces);
    source_lookup = zeros(size(mesh.faces, 1), 1); source_lookup(source_faces) = 1:numel(source_faces);
    dimensions = [numel(test_faces), numel(source_faces)];
    cache.S = complex(zeros(dimensions));
    cache.Po = complex(zeros([dimensions, 3]));
    cache.Ps = complex(zeros([dimensions, 3]));
    cache.M = complex(zeros([dimensions, 3, 3]));
    cache.test_lookup = test_lookup; cache.source_lookup = source_lookup;
    for test = 1:numel(test_faces)
        for source = 1:numel(source_faces)
            moments = triangle_pair_moments(mesh, test_faces(test), source_faces(source), physics, options);
            cache.S(test, source) = moments.S;
            cache.Po(test, source, :) = moments.Po;
            cache.Ps(test, source, :) = moments.Ps;
            cache.M(test, source, :, :) = moments.M;
        end
    end
end

function value = edge_impedance(mesh, test_edge, source_edge, cache, physics, options)
    test_item = mesh.basis(test_edge); source_item = mesh.basis(source_edge);
    vector_term = 0; divergence_term = 0;
    for ti = 1:2
        tf = test_item.faces(ti); tindex = cache.test_lookup(tf);
        at = mesh.vertices(test_item.opposite(ti), :);
        alpha_t = test_item.support_sign(ti) .* test_item.length ./ (2 .* mesh.face_area(tf));
        divergence_t = test_item.support_sign(ti) .* test_item.length ./ mesh.face_area(tf);
        for si = 1:2
            sf = source_item.faces(si); sindex = cache.source_lookup(sf);
            bs = mesh.vertices(source_item.opposite(si), :);
            alpha_s = source_item.support_sign(si) .* source_item.length ./ (2 .* mesh.face_area(sf));
            divergence_s = source_item.support_sign(si) .* source_item.length ./ mesh.face_area(sf);
            S = cache.S(tindex, sindex);
            Po = reshape(cache.Po(tindex, sindex, :), 1, 3);
            Ps = reshape(cache.Ps(tindex, sindex, :), 1, 3);
            M = reshape(cache.M(tindex, sindex, :, :), 3, 3);
            polynomial = trace(M) - sum(at .* Ps) - sum(bs .* Po) + sum(at .* bs) .* S;
            vector_term = vector_term + alpha_t .* alpha_s .* polynomial;
            divergence_term = divergence_term + divergence_t .* divergence_s .* S;
        end
    end
    if strcmp(options.time_convention, 'exp(-iwt)'), sign_value = 1; else, sign_value = -1; end
    value = sign_value .* 1i .* physics.omega .* physics.mu0 .* ...
        (vector_term - divergence_term ./ physics.k.^2);
end

function moments = triangle_pair_moments(mesh, test_face, source_face, physics, options)
    test_triangle = mesh.vertices(mesh.faces(test_face, :), :);
    source_triangle = mesh.vertices(mesh.faces(source_face, :), :);
    if test_face == source_face
        moments = self_triangle_moments(test_triangle, physics, options);
        return;
    end
    separation = norm(mean(test_triangle, 1) - mean(source_triangle, 1));
    size_measure = sqrt(mesh.face_area(test_face)) + sqrt(mesh.face_area(source_face));
    order = options.quadrature_order;
    if separation < options.near_distance_ratio .* size_measure
        order = options.near_quadrature_order;
    end
    [unit_points, unit_weights] = unit_triangle_quadrature(order);
    [test_points, test_weights] = map_triangle(unit_points, unit_weights, test_triangle);
    [source_points, source_weights] = map_triangle(unit_points, unit_weights, source_triangle);
    moments = product_moments(test_points, test_weights, source_points, source_weights, physics, options);
end

function moments = product_moments(test_points, test_weights, source_points, source_weights, physics, options)
    dx = bsxfun(@minus, test_points(:, 1), source_points(:, 1).');
    dy = bsxfun(@minus, test_points(:, 2), source_points(:, 2).');
    dz = bsxfun(@minus, test_points(:, 3), source_points(:, 3).');
    distance = sqrt(dx.^2 + dy.^2 + dz.^2);
    if any(distance(:) <= 0), error('bor_mom_closed_pec:Quadrature', 'Non-self quadrature encountered zero distance.'); end
    G = scalar_green(distance, physics.k, options.time_convention);
    W = bsxfun(@times, test_weights, source_weights.') .* G;
    moments.S = sum(W(:));
    moments.Po = (test_points.' * sum(W, 2)).';
    moments.Ps = source_points.' * sum(W, 1).';
    moments.M = test_points.' * W * source_points;
end

function moments = self_triangle_moments(triangle, physics, options)
    [unit_outer, weight_outer] = unit_triangle_quadrature(options.singular_quadrature_order);
    [outer_points, outer_weights] = map_triangle(unit_outer, weight_outer, triangle);
    [g, w] = gauss_interval(options.singular_quadrature_order);
    [U, V] = ndgrid(g, g); [WU, WV] = ndgrid(w, w);
    u = U(:); v = V(:); base_weight = WU(:) .* WV(:);
    S = 0; Po = complex(zeros(1, 3)); Ps = complex(zeros(1, 3)); M = complex(zeros(3, 3));
    edge_pairs = [1 2; 2 3; 3 1];
    for outer = 1:size(outer_points, 1)
        observation = outer_points(outer, :);
        inner_S = 0; inner_P = complex(zeros(1, 3));
        for part = 1:3
            a = triangle(edge_pairs(part, 1), :); b = triangle(edge_pairs(part, 2), :);
            qa = a - observation; qb = b - observation;
            direction = bsxfun(@times, 1 - v, qa) + bsxfun(@times, v, qb);
            source = bsxfun(@plus, observation, bsxfun(@times, u, direction));
            distance = u .* sqrt(sum(direction.^2, 2));
            jacobian = u .* norm(cross(qa, qb));
            kernel = scalar_green(distance, physics.k, options.time_convention);
            weighted = base_weight .* jacobian .* kernel;
            inner_S = inner_S + sum(weighted);
            inner_P = inner_P + sum(bsxfun(@times, source, weighted), 1);
        end
        factor = outer_weights(outer);
        S = S + factor .* inner_S;
        Po = Po + factor .* observation .* inner_S;
        Ps = Ps + factor .* inner_P;
        M = M + factor .* (observation.' * inner_P);
    end
    moments = struct('S', S, 'Po', Po, 'Ps', Ps, 'M', M);
end

function G = scalar_green(distance, k, convention)
    if any(distance(:) <= 0), error('bor_mom_closed_pec:Singular', 'Duffy mapping produced a zero distance.'); end
    if strcmp(convention, 'exp(-iwt)'), phase_sign = 1; else, phase_sign = -1; end
    G = exp(phase_sign .* 1i .* k .* distance) ./ (4 .* pi .* distance);
end

function coefficients = reconstruct_edge_coefficients(mesh, modes, modal)
    coefficients = complex(zeros(mesh.basis_count, 1));
    for orbit = 1:mesh.orbit_count
        for sector = 1:mesh.phi_count
            phi = 2 .* pi .* (sector - 1) ./ mesh.phi_count;
            value = 0;
            for mode_index = 1:numel(modes)
                value = value + exp(1i .* modes(mode_index) .* phi) .* modal(orbit, mode_index);
            end
            edge = mesh.orbit_edge_index(orbit, sector);
            coefficients(edge) = coefficients(edge) + mesh.orbit_basis_sign(orbit, sector) .* value;
        end
    end
end

function face_current = sample_face_currents(mesh, edge_coefficients)
    face_current = complex(zeros(size(mesh.faces, 1), 3));
    point = mesh.face_centroid;
    for edge = 1:mesh.basis_count
        item = mesh.basis(edge);
        for support = 1:2
            face = item.faces(support);
            alpha = item.support_sign(support) .* item.length ./ (2 .* mesh.face_area(face));
            opposite = mesh.vertices(item.opposite(support), :);
            face_current(face, :) = face_current(face, :) + ...
                edge_coefficients(edge) .* alpha .* (point(face, :) - opposite);
        end
    end
end

function result = farfield_request(solution, directions, request)
    validate_solution(solution);
    directions = normalize_rows(double(directions));
    order = integer_option(request, 'quadrature_order', solution.options.field_quadrature_order, 2);
    [unit_points, unit_weights] = unit_triangle_quadrature(order);
    electric = complex(zeros(size(directions)));
    for face = 1:size(solution.mesh.faces, 1)
        triangle = solution.mesh.vertices(solution.mesh.faces(face, :), :);
        [points, weights] = map_triangle(unit_points, unit_weights, triangle);
        current = current_on_face(solution.mesh, solution.edge_coefficients, face, points);
        phase = farfield_phase(points, directions, solution.physics.k, solution.time_convention);
        integral = phase * bsxfun(@times, current, weights);
        transverse = integral - directions .* sum(directions .* integral, 2);
        if strcmp(solution.time_convention, 'exp(-iwt)'), sign_value = 1; else, sign_value = -1; end
        electric = electric + sign_value .* 1i .* solution.physics.k .* ...
            solution.physics.eta .* transverse ./ (4 .* pi);
    end
    magnetic = cross(directions, electric, 2) ./ solution.physics.eta;
    result = struct('kind', 'bor_mom_farfield', 'direction_xyz', directions, ...
        'E_far_xyz', electric, 'H_far_xyz', magnetic, ...
        'time_convention', solution.time_convention, ...
        'definition', 'E(r)=E_far*exp(sign*i*k*r)/r');
end

function result = field_request(solution, observations, request)
    validate_solution(solution);
    observations = double(observations);
    if size(observations, 2) ~= 3 || any(~isfinite(observations(:)))
        error('bor_mom_closed_pec:Field', 'observation_xyz_m must be finite N-by-3 data.');
    end
    order = integer_option(request, 'quadrature_order', solution.options.field_quadrature_order, 2);
    [unit_points, unit_weights] = unit_triangle_quadrature(order);
    E = complex(zeros(size(observations))); H = complex(zeros(size(observations)));
    for face = 1:size(solution.mesh.faces, 1)
        triangle = solution.mesh.vertices(solution.mesh.faces(face, :), :);
        [points, weights] = map_triangle(unit_points, unit_weights, triangle);
        current = current_on_face(solution.mesh, solution.edge_coefficients, face, points);
        [face_E, face_H] = field_from_samples(observations, points, current, weights, ...
            solution.physics, solution.time_convention);
        E = E + face_E; H = H + face_H;
    end
    result = struct('kind', 'bor_mom_field', 'observation_xyz_m', observations, ...
        'E_xyz', E, 'H_xyz', H, 'time_convention', solution.time_convention);
end

function result = current_surface_request(solution, request)
    validate_solution(solution);
    order = integer_option(request, 'quadrature_order', ...
        solution.options.field_quadrature_order, 2);
    result = sample_current_surface(solution.mesh, ...
        solution.edge_coefficients, order, solution.time_convention);
end

function surface = sample_current_surface(mesh, edge_coefficients, order, convention)
    [unit_points, unit_weights] = unit_triangle_quadrature(order);
    points_per_face = numel(unit_weights);
    sample_count = size(mesh.faces, 1) .* points_per_face;
    position = zeros(sample_count, 3);
    normal = zeros(sample_count, 3);
    weights = zeros(sample_count, 1);
    current = complex(zeros(sample_count, 3));
    cursor = 0;
    for face = 1:size(mesh.faces, 1)
        triangle = mesh.vertices(mesh.faces(face, :), :);
        [face_points, face_weights] = map_triangle( ...
            unit_points, unit_weights, triangle);
        rows = cursor + (1:points_per_face);
        face_normal = cross(triangle(2, :) - triangle(1, :), ...
            triangle(3, :) - triangle(1, :));
        face_normal = face_normal ./ norm(face_normal);
        position(rows, :) = face_points;
        normal(rows, :) = repmat(face_normal, points_per_face, 1);
        weights(rows) = face_weights;
        current(rows, :) = current_on_face(mesh, edge_coefficients, ...
            face, face_points);
        cursor = cursor + points_per_face;
    end
    scale = max(1, max(abs(position(:))));
    grouping_tolerance = 1e-10 .* scale;
    rho = sqrt(position(:, 1).^2 + position(:, 2).^2);
    ring_key = round([rho, position(:, 3)] ./ grouping_tolerance);
    [~, ~, radial_index] = unique(ring_key, 'rows');
    surface = struct('kind', 'current_area', ...
        'x_global', position, 'normal_global', normal, ...
        'integration_weight', weights, 'radial_index', radial_index, ...
        'current', struct('j_xyz', current, ...
            'time_convention', convention), ...
        'frame_world_rotation', eye(3), ...
        'frame_world_translation', [0, 0, 0], ...
        'surface_kind', mesh.surface_kind, ...
        'quadrature_order', order, 'source', 'BoR-MoM RWG');
end

function current = current_on_face(mesh, edge_coefficients, face, points)
    current = complex(zeros(size(points)));
    for edge = 1:mesh.basis_count
        item = mesh.basis(edge);
        support = find(item.faces == face, 1);
        if isempty(support), continue; end
        alpha = item.support_sign(support) .* item.length ./ (2 .* mesh.face_area(face));
        opposite = mesh.vertices(item.opposite(support), :);
        current = current + edge_coefficients(edge) .* alpha .* bsxfun(@minus, points, opposite);
    end
end

function phase = farfield_phase(points, directions, k, convention)
    argument = directions * points.';
    if strcmp(convention, 'exp(-iwt)'), phase = exp(-1i .* k .* argument);
    else, phase = exp(1i .* k .* argument); end
end

function [E, H] = field_from_samples(observations, sources, current, weights, physics, convention)
    E = complex(zeros(size(observations))); H = complex(zeros(size(observations)));
    weighted_current = bsxfun(@times, current, weights);
    if strcmp(convention, 'exp(-iwt)'), sign_value = 1; else, sign_value = -1; end
    for observation = 1:size(observations, 1)
        delta = bsxfun(@minus, observations(observation, :), sources);
        distance = sqrt(sum(delta.^2, 2));
        if any(distance <= 0), error('bor_mom_closed_pec:FieldOnSurface', 'Field points must not lie on the source surface.'); end
        direction = bsxfun(@rdivide, delta, distance);
        phase = exp(sign_value .* 1i .* physics.k .* distance) ./ (4 .* pi);
        G = phase ./ distance;
        G1 = phase .* (-1 ./ distance.^2 + sign_value .* 1i .* physics.k ./ distance);
        G2 = phase .* (2 ./ distance.^3 - 2 .* sign_value .* 1i .* physics.k ./ ...
            distance.^2 - physics.k.^2 ./ distance);
        gradient = bsxfun(@times, direction, G1);
        H(observation, :) = sum(cross(gradient, weighted_current, 2), 1);
        radial_current = sum(direction .* weighted_current, 2);
        hessian_current = bsxfun(@times, direction, G2 .* radial_current) + ...
            bsxfun(@times, weighted_current - bsxfun(@times, direction, radial_current), G1 ./ distance);
        dyadic = bsxfun(@times, weighted_current, G) + hessian_current ./ physics.k.^2;
        E(observation, :) = sign_value .* 1i .* physics.omega .* physics.mu0 .* sum(dyadic, 1);
    end
end

function electric = incident_electric(incident, points, physics, convention)
    if ~isstruct(incident) || ~isfield(incident, 'type')
        error('bor_mom_closed_pec:Incident', 'incident requires a type.');
    end
    kind = lower(char(incident.type));
    if strcmp(kind, 'plane_wave')
        require_fields(incident, {'direction_xyz', 'polarization_xyz'});
        direction = normalize_rows(double(incident.direction_xyz));
        if size(direction, 1) ~= 1, error('bor_mom_closed_pec:Incident', 'Plane-wave direction must be 1-by-3.'); end
        polarization = complex(double(incident.polarization_xyz(:).'));
        if numel(polarization) ~= 3 || any(~isfinite(real(polarization))) || any(~isfinite(imag(polarization)))
            error('bor_mom_closed_pec:Incident', 'Plane-wave polarization must be finite 1-by-3 data.');
        end
        polarization = polarization - direction .* sum(conj(direction) .* polarization);
        if norm(polarization) <= 0, error('bor_mom_closed_pec:Incident', 'Plane-wave polarization is parallel to propagation.'); end
        amplitude = 1;
        if isfield(incident, 'amplitude'), amplitude = incident.amplitude; end
        if strcmp(convention, 'exp(-iwt)'), sign_value = 1; else, sign_value = -1; end
        phase = exp(sign_value .* 1i .* physics.k .* (points * direction.'));
        electric = bsxfun(@times, phase, amplitude .* polarization);
    elseif strcmp(kind, 'callback')
        if ~isfield(incident, 'evaluate_e') || ~isa(incident.evaluate_e, 'function_handle')
            error('bor_mom_closed_pec:Incident', 'Callback incident requires evaluate_e(points).');
        end
        electric = incident.evaluate_e(points);
        if ~isequal(size(electric), size(points))
            error('bor_mom_closed_pec:Incident', 'Incident callback must return N-by-3 E data.');
        end
    else
        error('bor_mom_closed_pec:Incident', 'Unsupported incident type: %s.', kind);
    end
end

function [points, weights] = unit_triangle_quadrature(order)
    [u, wu] = gauss_interval(order); [v, wv] = gauss_interval(order);
    [U, V] = ndgrid(u, v); [WU, WV] = ndgrid(wu, wv);
    points = [U(:), (1 - U(:)) .* V(:)];
    weights = WU(:) .* WV(:) .* (1 - U(:));
end

function [points, weights] = map_triangle(unit_points, unit_weights, triangle)
    e1 = triangle(2, :) - triangle(1, :); e2 = triangle(3, :) - triangle(1, :);
    points = bsxfun(@plus, triangle(1, :), ...
        bsxfun(@times, unit_points(:, 1), e1) + bsxfun(@times, unit_points(:, 2), e2));
    jacobian = norm(cross(e1, e2));
    weights = unit_weights .* jacobian;
end

function [nodes, weights] = gauss_interval(order)
    index = (1:(order - 1)).'; beta = index ./ sqrt(4 .* index.^2 - 1);
    matrix = diag(beta, 1) + diag(beta, -1);
    [vectors, values] = eig(matrix);
    nodes = (diag(values) + 1) ./ 2;
    weights = vectors(1, :).^2;
    [nodes, permutation] = sort(nodes); weights = weights(permutation).';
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

function physics = normalize_physics(input)
    require_fields(input, {'f', 'k', 'mu_0', 'epsilon_0', 'eta_0_imp'});
    physics = struct('eps0', double(input.epsilon_0), ...
        'mu0', double(input.mu_0), 'frequency_hz', double(input.f), ...
        'omega', 2 .* pi .* double(input.f), 'k', double(input.k), ...
        'eta', double(input.eta_0_imp));
    physics.lambda_m = 2 .* pi ./ physics.k;
    physics.c = physics.frequency_hz .* physics.lambda_m;
end

function values = validate_modes(values, phi_count)
    values = double(values(:).');
    if isempty(values) || any(~isfinite(values)) || any(values ~= round(values))
        error('bor_mom_closed_pec:Modes', 'm_values must contain finite integers.');
    end
    if any(abs(values) > floor((phi_count - 1) ./ 2))
        error('bor_mom_closed_pec:Modes', 'phi_count does not resolve every requested azimuthal mode.');
    end
    values = unique(values, 'stable');
end

function value = normalize_rows(value)
    if isvector(value) && numel(value) == 3, value = value(:).'; end
    if size(value, 2) ~= 3 || any(~isfinite(value(:)))
        error('bor_mom_closed_pec:Vector', 'Direction data must be finite N-by-3.');
    end
    lengths = sqrt(sum(abs(value).^2, 2));
    if any(lengths <= 0), error('bor_mom_closed_pec:Vector', 'Direction rows must be nonzero.'); end
    value = bsxfun(@rdivide, value, lengths);
end

function validate_solution(solution)
    required = {'mesh', 'edge_coefficients', 'physics', 'time_convention', 'options'};
    if ~isstruct(solution) || ~all(isfield(solution, required))
        error('bor_mom_closed_pec:Solution', 'A complete BoR-MoM solution is required.');
    end
end

function require_fields(value, names)
    for index = 1:numel(names)
        if ~isfield(value, names{index})
            error('bor_mom_closed_pec:Request', 'Request requires %s.', names{index});
        end
    end
end

function value = text_option(input, name, fallback)
    if isfield(input, name) && ~isempty(input.(name)), value = char(input.(name)); else, value = fallback; end
end

function value = numeric_option(input, name, fallback)
    if isfield(input, name) && ~isempty(input.(name)), value = double(input.(name)); else, value = fallback; end
end

function value = scalar_option(input, name, fallback)
    value = numeric_option(input, name, fallback);
    if ~isscalar(value) || ~isfinite(value), error('bor_mom_closed_pec:Option', '%s must be a finite scalar.', name); end
end

function value = integer_option(input, name, fallback, minimum)
    value = scalar_option(input, name, fallback);
    if value < minimum || value ~= round(value)
        error('bor_mom_closed_pec:Option', '%s must be an integer >= %d.', name, minimum);
    end
end

function value = logical_option(input, name, fallback)
    if isfield(input, name) && ~isempty(input.(name)), value = logical(input.(name)); else, value = fallback; end
    if ~isscalar(value), error('bor_mom_closed_pec:Option', '%s must be scalar.', name); end
end

function [combined,profiles]=cluster_geometry(request,options,kind)
parts=cell(size(request.members));profiles=parts;
for i=1:numel(parts)
    m=request.members{i};r=request;r.meridian_rho_z_m=m.profile_rho_z_m;
    if isfield(m,'options'),for f=fieldnames(m.options).',r.(f{1})=m.options.(f{1});end,end
    local=normalize_options(r,kind);
    q=r.meridian_rho_z_m;
    if q(1,1)==0 && q(end,1)>0
        q=drd_boc_closed_geometry.close_disk(q,r);
    end
    p=prepare_profile(q,local,kind);
    p(:,2)=p(:,2)*m.axis_sign+m.shift;
    if m.axis_sign<0 && strcmp(kind,'closed'),p=flipud(p);end
    profiles{i}=p;parts{i}=build_rwg_mesh(p,options.phi_count,kind);
end
drd_boc_closed_geometry.check_clearance(profiles,kind);
combined=drd_boc_closed_geometry.join_mesh(parts,false);
combined.profiles=profiles;combined.member_ids=cellfun(@(m)m.id,request.members,'UniformOutput',false);
end
