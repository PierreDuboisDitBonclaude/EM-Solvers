function [field, info] = ptd_shore_yaghjian_fp64_compat(source, target, phys, options)
%PTD_SHORE_YAGHJIAN Shore-Yaghjian edge diffraction for supplied edge data.
%   SOURCE contains edge geometry and incident E/H/direction arrays.
%   OPTIONS.mode is near (default) or far.

    if nargin < 4 || isempty(options), options = struct(); end
    validate_phys(phys);
    [edges, incident] = prepare_public_source(source);
    mode = text_option(options, 'mode', 'near');
    if strcmp(mode, 'near')
        require_fields(target, {'xyz_m'}); targets = double(target.xyz_m);
    elseif strcmp(mode, 'far')
        require_fields(target, {'direction_xyz'}); targets = normalize_rows(double(target.direction_xyz));
    else
        error('ptd_shore_yaghjian:Mode', 'Mode must be near or far.');
    end
    if size(targets, 2) ~= 3 || any(~isfinite(targets(:)))
        error('ptd_shore_yaghjian:Target', 'Targets must be finite N-by-3 data.');
    end
    backend = text_option(options, 'backend', 'mcode_serial');
    started = tic;
    settings = drd_boc_closed_ptd.core.ptd_shore_yaghjian_settings(option(options, 'settings', struct()));
    prepared = drd_boc_closed_ptd.core.ptd_shore_yaghjian_prepare(edges, incident, settings);
    radius = double(option(target, 'observation_radius_m', 1));
    calculate_E = logical(option(options, 'calculate_electric', true));
    calculate_H = logical(option(options, 'calculate_magnetic', true));
    if isfield(options, 'backend_function') && ~isempty(options.backend_function)
        if ~isa(options.backend_function, 'function_handle')
            error('ptd_shore_yaghjian:BackendFunction', ...
                'options.backend_function must be a function handle.');
        end
        [E, H, backend_info] = options.backend_function( ...
            prepared, targets, phys, settings, mode, radius, ...
            calculate_E, calculate_H, options);
    elseif strcmp(backend, 'mcode_serial')
        block_size = max(1, round(double(option(options, 'target_block_size', 128))));
        E = conditional_zeros(size(targets, 1), calculate_E);
        H = conditional_zeros(size(targets, 1), calculate_H);
        for first = 1:block_size:size(targets, 1)
            rows = first:min(first + block_size - 1, size(targets, 1));
            block = drd_boc_closed_ptd.core.ptd_shore_yaghjian_block(targets(rows, :), prepared, ...
                phys, settings, mode, radius, calculate_E, calculate_H);
            if calculate_E, E(rows, :) = block.E; end
            if calculate_H, H(rows, :) = block.H; end
        end
        backend_info = struct('source_point_count', prepared.source_count);
    else
        error('ptd_shore_yaghjian:BackendUnavailable', ...
            'This backend requires options.backend_function.');
    end
    field = struct('E_Vpm', E, 'H_Apm', H, ...
        'time_convention', 'exp(+j*omega*t)');
    if strcmp(mode, 'near')
        field.xyz_m = targets;
        field.representation = 'full_finite_distance_field';
    else
        field.direction_xyz = targets;
        field.observation_radius_m = double(option(target, 'observation_radius_m', 1));
        field.representation = 'asymptotic_field_at_radius';
    end
    info = struct('algorithm', 'shore_yaghjian_1987', 'backend', backend, ...
        'precision', 'fp64', 'elapsed_seconds', toc(started), ...
        'backend_info', backend_info);
end

function [edges, incident] = prepare_public_source(source)
    required = {'xyz_m', 'inward_tangent_xyz', 'normal_xyz', ...
        'edge_tangent_xyz', 'dl_m', 'group_id', 'incident_E_Vpm', ...
        'incident_H_Apm', 'direction_to_source_xyz'};
    require_fields(source, required);
    n = size(source.xyz_m, 1);
    arrays = {source.inward_tangent_xyz, source.normal_xyz, ...
        source.edge_tangent_xyz, source.incident_E_Vpm, ...
        source.incident_H_Apm, source.direction_to_source_xyz};
    if size(source.xyz_m, 2) ~= 3 || any(cellfun(@(x) ~isequal(size(x), [n, 3]), arrays)) || ...
            numel(source.dl_m) ~= n || numel(source.group_id) ~= n
        error('ptd_shore_yaghjian:Source', 'Source arrays are inconsistent.');
    end
    groups = unique(double(source.group_id(:)), 'stable');
    edge_template = struct('name', '', 'point_count', 0, ...
        'point', zeros(0, 3), 'x_hat', zeros(0, 3), ...
        'normal', zeros(0, 3), 't_hat', zeros(0, 3), ...
        'line_weight', zeros(0, 1));
    edges = repmat(edge_template, numel(groups), 1);
    incident = cell(numel(groups), 1);
    names = option(source, 'group_name', {});
    for group_index = 1:numel(groups)
        rows = find(double(source.group_id(:)) == groups(group_index));
        name = sprintf('Edge %d', groups(group_index));
        if iscell(names) && numel(names) >= group_index, name = char(names{group_index}); end
        edges(group_index) = struct('name', name, 'point_count', numel(rows), ...
            'point', double(source.xyz_m(rows, :)), ...
            'x_hat', normalize_rows(double(source.inward_tangent_xyz(rows, :))), ...
            'normal', normalize_rows(double(source.normal_xyz(rows, :))), ...
            't_hat', normalize_rows(double(source.edge_tangent_xyz(rows, :))), ...
            'line_weight', double(source.dl_m(rows))); %#ok<AGROW>
        incident{group_index} = struct( ...
            'E_xyz', complex(double(source.incident_E_Vpm(rows, :))), ...
            'H_xyz', complex(double(source.incident_H_Apm(rows, :))), ...
            'direction_to_source', double(source.direction_to_source_xyz(rows, :)));
    end
end

function value = conditional_zeros(count, enabled)
    if enabled, value = complex(zeros(count, 3)); else, value = []; end
end

function validate_phys(phys)
    if ~isstruct(phys) || ~all(isfield(phys, {'k', 'eta_0_imp'}))
        error('ptd_shore_yaghjian:Phys', 'phys requires k and eta_0_imp.');
    end
end

function require_fields(value, names)
    if ~isstruct(value) || ~all(isfield(value, names))
        error('ptd_shore_yaghjian:Input', 'Required input field is missing.');
    end
end

function rows = normalize_rows(rows)
    magnitude = sqrt(sum(rows.^2, 2));
    if any(~isfinite(rows(:))) || any(magnitude <= 0)
        error('ptd_shore_yaghjian:Direction', 'Direction rows must be finite and nonzero.');
    end
    rows = bsxfun(@rdivide, rows, magnitude);
end

function value = text_option(options, name, fallback)
    value = lower(strtrim(char(option(options, name, fallback))));
end

function value = option(options, name, fallback)
    value = fallback;
    if isstruct(options) && isfield(options, name) && ~isempty(options.(name))
        value = options.(name);
    end
end
