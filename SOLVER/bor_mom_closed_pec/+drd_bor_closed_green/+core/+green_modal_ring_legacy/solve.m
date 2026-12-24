function [E_total, H_total, execution] = solve( ...
        observation_points, source_points, source_current, source_weight, ...
        phys, options)
%SOLVE Independent blocked Green kernel for legacy modal ring transfer.
%
%   It uses the electric-current Green equations in a separate execution
%   path so legacy modal-ring work cannot alter the direct implementation.

    if nargin < 6 || isempty(options)
        options = struct();
    end
    options = normalize_options(options);
    [observation_points, source_points, source_current, source_weight] = ...
        validate_inputs(observation_points, source_points, source_current, ...
        source_weight, phys);

    observation_count = size(observation_points, 1);
    source_count = size(source_points, 1);
    plan = build_plan(observation_count, source_count, options);
    H_total = complex(zeros(observation_count, 3));
    if options.calculate_electric
        E_total = complex(zeros(observation_count, 3));
    else
        E_total = [];
    end

    timer = tic;
    if strcmp(options.backend, 'gpu')
        observation_device = gpuArray(observation_points);
        source_device = gpuArray(source_points);
        current_device = gpuArray(source_current);
        weight_device = gpuArray(source_weight);
        for block_index = 1:plan.block_count
            rows = plan.ranges(block_index, 1):plan.ranges(block_index, 2);
            [E_block, H_block] = green_block( ...
                observation_device(rows, :), source_device, ...
                current_device, weight_device, phys, ...
                options.calculate_electric, true);
            H_total(rows, :) = gather(H_block);
            if options.calculate_electric
                E_total(rows, :) = gather(E_block);
            end
        end
    else
        for block_index = 1:plan.block_count
            rows = plan.ranges(block_index, 1):plan.ranges(block_index, 2);
            [E_block, H_block] = green_block( ...
                observation_points(rows, :), source_points, ...
                source_current, source_weight, phys, ...
                options.calculate_electric, false);
            H_total(rows, :) = H_block;
            if options.calculate_electric
                E_total(rows, :) = E_block;
            end
        end
    end
    elapsed_seconds = toc(timer);

    execution = struct('method', 'independent_modal_ring_green', ...
        'backend', options.backend, 'precision', 'double', ...
        'calculate_electric', options.calculate_electric, ...
        'observation_count', observation_count, ...
        'source_count', source_count, ...
        'interaction_count', double(observation_count) .* ...
            double(source_count), ...
        'elapsed_seconds', elapsed_seconds, 'plan', plan);
end

function options = normalize_options(options)
    options.calculate_electric = logical(field_or_default( ...
        options, 'calculate_electric', false));
    options.block_memory_mb = double(field_or_default( ...
        options, 'block_memory_mb', 512));
    backend = lower(strtrim(char(field_or_default( ...
        options, 'backend', 'cpu'))));
    if strcmp(backend, 'auto')
        if drd_bor_closed_green.native('exists', 'core/+green_modal_ring_legacy/solve.m', 'gpuDeviceCount', 'file') ~= 0 && gpuDeviceCount > 0
            backend = 'gpu';
        else
            backend = 'cpu';
        end
    end
    if ~any(strcmp(backend, {'cpu', 'gpu'}))
        error('green_modal_ring_kernel backend must be cpu, gpu or auto.');
    end
    if strcmp(backend, 'gpu') && ...
            (drd_bor_closed_green.native('exists', 'core/+green_modal_ring_legacy/solve.m', 'gpuDeviceCount', 'file') == 0 || gpuDeviceCount < 1)
        error('green_modal_ring_kernel requested a MATLAB GPU that is unavailable.');
    end
    if ~isscalar(options.block_memory_mb) || ...
            ~isfinite(options.block_memory_mb) || ...
            options.block_memory_mb <= 0
        error('block_memory_mb must be a positive finite scalar.');
    end
    options.backend = backend;
end

function [observation, source, current, weight] = validate_inputs( ...
        observation, source, current, weight, phys)
    observation = n_by_3(observation, 'observation_points');
    source = n_by_3(source, 'source_points');
    current = n_by_3(current, 'source_current');
    weight = weight(:);
    if ~isa(observation, 'double') || ~isa(source, 'double') || ...
            ~isa(current, 'double') || ~isa(weight, 'double')
        error('green_modal_ring_legacy requires Double Precision inputs.');
    end
    if size(source, 1) ~= size(current, 1) || ...
            size(source, 1) ~= numel(weight)
        error('Source points, currents and weights must have equal length.');
    end
    if isempty(observation) || isempty(source) || ...
            any(~isfinite(observation(:))) || any(~isfinite(source(:))) || ...
            any(~isfinite(current(:))) || any(~isfinite(weight(:)))
        error('green_modal_ring_legacy inputs must be nonempty and finite.');
    end
    if ~isstruct(phys) || ~isfield(phys, 'k') || ...
            ~isfield(phys, 'f') || ~isfield(phys, 'mu_0')
        error('phys must provide k, f and mu_0.');
    end
end

function value = n_by_3(value, name)
    if isvector(value) && numel(value) == 3
        value = value(:).';
    end
    if size(value, 2) ~= 3
        error('%s must be an Nx3 array.', name);
    end
end

function plan = build_plan(observation_count, source_count, options)
    if options.calculate_electric
        bytes_per_pair = 352;
    else
        bytes_per_pair = 192;
    end
    if strcmp(options.backend, 'gpu')
        bytes_per_pair = ceil(1.15 .* bytes_per_pair);
    end
    memory_bytes = options.block_memory_mb .* 2^20;
    block_rows = floor(memory_bytes ./ ...
        (bytes_per_pair .* double(source_count)));
    block_rows = max(1, min(observation_count, block_rows));
    block_count = ceil(observation_count ./ block_rows);
    ranges = zeros(block_count, 2);
    for index = 1:block_count
        ranges(index, :) = [(index - 1) .* block_rows + 1, ...
            min(index .* block_rows, observation_count)];
    end
    plan = struct('block_rows', block_rows, ...
        'block_count', block_count, 'ranges', ranges, ...
        'bytes_per_pair', bytes_per_pair, ...
        'estimated_block_memory_mb', ...
            block_rows .* source_count .* bytes_per_pair ./ 2^20);
end

function [E_block, H_block] = green_block( ...
        observation, source, current, weight, phys, ...
        calculate_electric, on_gpu)
    dx = bsxfun(@minus, observation(:, 1), source(:, 1).');
    dy = bsxfun(@minus, observation(:, 2), source(:, 2).');
    dz = bsxfun(@minus, observation(:, 3), source(:, 3).');
    distance = sqrt(dx .^ 2 + dy .^ 2 + dz .^ 2);
    invalid = any(distance(:) <= 0);
    if on_gpu
        invalid = gather(invalid);
    end
    if invalid
        error('Modal-ring source and observation points must not coincide.');
    end

    rx = dx ./ distance;
    ry = dy ./ distance;
    rz = dz ./ distance;
    clear dx dy dz
    phase = exp(-1i .* phys.k .* distance) ./ (4 .* pi);
    G1 = -phase .* (1 + 1i .* phys.k .* distance) ./ distance .^ 2;
    gx = G1 .* rx;
    gy = G1 .* ry;
    gz = G1 .* rz;
    weighted_current = bsxfun(@times, current, weight);
    H_block = [ ...
        gy * weighted_current(:, 3) - gz * weighted_current(:, 2), ...
        gz * weighted_current(:, 1) - gx * weighted_current(:, 3), ...
        gx * weighted_current(:, 2) - gy * weighted_current(:, 1)];

    if ~calculate_electric
        E_block = [];
        return;
    end
    G = phase ./ distance;
    G2 = phase .* (2 + 2i .* phys.k .* distance - ...
        phys.k .^ 2 .* distance .^ 2) ./ distance .^ 3;
    radial_derivative = G1 ./ distance;
    radial_current = bsxfun(@times, rx, current(:, 1).') + ...
        bsxfun(@times, ry, current(:, 2).') + ...
        bsxfun(@times, rz, current(:, 3).');
    factor = -1i .* (2 .* pi .* phys.f) .* phys.mu_0;
    E_block = [ ...
        electric_component(rx, current(:, 1), radial_current, G, G2, ...
            radial_derivative, phys.k, weight, factor), ...
        electric_component(ry, current(:, 2), radial_current, G, G2, ...
            radial_derivative, phys.k, weight, factor), ...
        electric_component(rz, current(:, 3), radial_current, G, G2, ...
            radial_derivative, phys.k, weight, factor)];
end

function value = electric_component(direction, current, radial_current, ...
        G, G2, radial_derivative, k, weight, factor)
    radial_part = direction .* radial_current;
    transverse_part = bsxfun(@minus, current.', radial_part);
    hessian_current = G2 .* radial_part + ...
        radial_derivative .* transverse_part;
    dyadic_current = bsxfun(@times, G, current.') + ...
        hessian_current ./ k .^ 2;
    value = factor .* (dyadic_current * weight);
end

function value = field_or_default(data, name, default_value)
    if isfield(data, name)
        value = data.(name);
    else
        value = default_value;
    end
end
