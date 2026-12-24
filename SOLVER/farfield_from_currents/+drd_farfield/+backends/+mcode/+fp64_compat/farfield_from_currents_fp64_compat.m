function [field, info] = farfield_from_currents_fp64_compat(source, target, phys, options)
%FARFIELD_FROM_CURRENTS Radiation from weighted electric surface currents.
%   SOURCE.xyz_m, SOURCE.J_Apm and SOURCE.dS_m2 contain global SI data.
%   TARGET.direction_xyz contains one nonzero direction per output row.
%   OPTIONS.output is 'at_radius' (default) or 'pattern'.

    if nargin < 4 || isempty(options), options = struct(); end
    validate_phys(phys);
    [xyz, current, weight] = validate_source(source);
    if ~isstruct(target) || ~isfield(target, 'direction_xyz')
        error('farfield_from_currents:Target', 'target.direction_xyz is required.');
    end
    direction = normalize_rows(double(target.direction_xyz));
    algorithm = text_option(options, 'algorithm', 'direct');
    backend = text_option(options, 'backend', 'mcode_serial');
    radius = numeric_option(target, 'observation_radius_m', 1);
    if ~isscalar(radius) || ~isfinite(radius) || radius <= 0
        error('farfield_from_currents:Radius', 'Observation radius must be positive.');
    end
    started = tic;
    if isfield(options, 'backend_function') && ~isempty(options.backend_function)
        [E, backend_info] = options.backend_function(xyz, current, weight, ...
            direction, phys, radius, options);
    elseif strcmp(algorithm, 'direct') && strcmp(backend, 'mcode_serial')
        E = direct_farfield(xyz, current, weight, direction, phys, radius, options);
        backend_info = struct();
    else
        error('farfield_from_currents:BackendUnavailable', ...
            'This backend requires options.backend_function.');
    end
    H = cross(direction, E, 2) ./ phys.eta_0_imp;
    output = text_option(options, 'output', 'at_radius');
    if strcmp(output, 'pattern')
        factor = radius .* exp(1i .* phys.k .* radius);
        field = struct('direction_xyz', direction, ...
            'E_radiation_V', E .* factor, 'H_radiation_A', H .* factor, ...
            'representation', 'radiation_pattern', ...
            'reference_origin_xyz_m', [0, 0, 0], ...
            'time_convention', 'exp(+j*omega*t)');
    elseif strcmp(output, 'at_radius')
        field = struct('direction_xyz', direction, ...
            'observation_radius_m', radius, 'E_Vpm', E, 'H_Apm', H, ...
            'representation', 'asymptotic_field_at_radius', ...
            'time_convention', 'exp(+j*omega*t)');
    else
        error('farfield_from_currents:Output', 'Unknown output mode %s.', output);
    end
    info = struct('algorithm', algorithm, 'backend', backend, ...
        'precision', 'fp64', 'source_point_count', size(xyz, 1), ...
        'direction_count', size(direction, 1), ...
        'elapsed_seconds', toc(started), 'backend_info', backend_info);
end

function E = direct_farfield(xyz, current, weight, direction, phys, radius, options)
    weighted = bsxfun(@times, current, weight);
    factor = -1i .* (2 .* pi .* phys.f) .* phys.mu_0 .* ...
        exp(-1i .* phys.k .* radius) ./ (4 .* pi .* radius);
    block_size = round(numeric_option(options, 'direction_block_size', 256));
    block_size = max(1, block_size);
    E = complex(zeros(size(direction)));
    for first = 1:block_size:size(direction, 1)
        rows = first:min(first + block_size - 1, size(direction, 1));
        d = direction(rows, :);
        phase = exp(1i .* phys.k .* (d * xyz.'));
        summed = phase * weighted;
        radial = sum(d .* summed, 2);
        E(rows, :) = factor .* (summed - bsxfun(@times, radial, d));
    end
end

function [xyz, current, weight] = validate_source(source)
    required = {'xyz_m', 'J_Apm', 'dS_m2'};
    if ~isstruct(source) || ~all(isfield(source, required))
        error('farfield_from_currents:Source', ...
            'source.xyz_m, source.J_Apm and source.dS_m2 are required.');
    end
    xyz = double(source.xyz_m);
    current = complex(double(source.J_Apm));
    weight = double(source.dS_m2(:));
    if size(xyz, 2) ~= 3 || ~isequal(size(current), size(xyz)) || ...
            numel(weight) ~= size(xyz, 1) || any(~isfinite(xyz(:))) || ...
            any(~isfinite(weight)) || any(weight <= 0)
        error('farfield_from_currents:Source', 'Source arrays are inconsistent.');
    end
end

function validate_phys(phys)
    if ~isstruct(phys) || ~all(isfield(phys, {'f', 'k', 'mu_0', 'eta_0_imp'}))
        error('farfield_from_currents:Phys', 'phys requires f, k, mu_0 and eta_0_imp.');
    end
end

function value = normalize_rows(value)
    length_value = sqrt(sum(value .^ 2, 2));
    if isempty(value) || size(value, 2) ~= 3 || any(~isfinite(value(:))) || any(length_value <= 0)
        error('farfield_from_currents:Directions', 'Directions must be finite nonzero N-by-3 rows.');
    end
    value = bsxfun(@rdivide, value, length_value);
end

function value = text_option(options, name, fallback)
    value = lower(strtrim(char(option(options, name, fallback))));
end

function value = numeric_option(options, name, fallback)
    value = double(option(options, name, fallback));
end

function value = option(options, name, fallback)
    value = fallback;
    if isstruct(options) && isfield(options, name) && ~isempty(options.(name))
        value = options.(name);
    end
end
