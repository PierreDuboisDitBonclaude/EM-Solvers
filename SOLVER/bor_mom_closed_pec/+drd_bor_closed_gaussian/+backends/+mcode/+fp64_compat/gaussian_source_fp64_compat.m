function [field, info] = gaussian_source_fp64_compat(source, target, phys, options)
%GAUSSIAN_SOURCE Evaluate the established Gaussian feed model in global SI data.
%   SOURCE defines pose, taper, taper angle, polarization and radiated power.
%   TARGET.xyz_m contains evaluation points; TARGET.normal_xyz is optional.

    if nargin < 4 || isempty(options), options = struct(); end
    validate_phys(phys);
    validate_source(source);
    if isstruct(target)
        if ~isfield(target, 'xyz_m')
            error('gaussian_source:Target', 'target.xyz_m is required.');
        end
        xyz = double(target.xyz_m);
    else
        xyz = double(target);
        target = struct('xyz_m', xyz);
    end
    if isempty(xyz) || size(xyz, 2) ~= 3 || any(~isfinite(xyz(:)))
        error('gaussian_source:Target', 'Target points must be finite N-by-3 data.');
    end
    mode = text_option(options, 'evaluation', 'near');
    if strcmp(mode, 'near'), evaluation_mode = 'source';
    elseif strcmp(mode, 'far'), evaluation_mode = 'farfield';
    else, error('gaussian_source:Mode', 'Evaluation must be near or far.'); end
    backend = text_option(options, 'backend', 'mcode_serial');
    if ~strcmp(backend, 'mcode_serial')
        if isfield(options, 'backend_function') && ~isempty(options.backend_function)
            [field, info] = options.backend_function(source, target, phys, options);
            return;
        end
        error('gaussian_source:BackendUnavailable', ...
            'This backend requires options.backend_function.');
    end
    position = reshape(double(source.position_xyz_m), 1, 3);
    rotation = double(source.rotation_local_to_global);
    local = bsxfun(@minus, xyz, position) * rotation;
    radius = sqrt(sum(local.^2, 2));
    if any(radius <= 0)
        error('gaussian_source:Target', 'A target point lies at the feed origin.');
    end
    theta = acos(max(-1, min(1, local(:, 3) ./ radius)));
    phi = atan2(local(:, 2), local(:, 1));
    feed = struct('deg', double(source.taper_angle_deg), ...
        'taper_db', double(source.taper_db), ...
        'polarization', char(source.polarization), ...
        'field_model', option(source, 'field_model', 'gaussian_nearfield_heras_csp'));
    power = double(option(source, 'radiated_power_w', 4 .* pi));
    started = tic;
    evaluated = drd_bor_closed_gaussian.core.gaussian_beam(feed, [radius, theta, phi], phys, evaluation_mode, power);
    E = evaluated.E_xyz * rotation.';
    H = evaluated.H_xyz * rotation.';
    field = struct('xyz_m', xyz, 'E_Vpm', E, 'H_Apm', H, ...
        'evaluated_model', evaluated.evaluated_model, ...
        'time_convention', 'exp(+j*omega*t)');
    calculate_current = logical(option(options, 'calculate_current', ...
        isfield(target, 'normal_xyz') && ~isempty(target.normal_xyz)));
    if calculate_current
        if ~isfield(target, 'normal_xyz') || ~isequal(size(target.normal_xyz), size(xyz))
            error('gaussian_source:Target', ...
                'target.normal_xyz must match target.xyz_m for current output.');
        end
        normal = normalize_rows(double(target.normal_xyz));
        field.normal_xyz = normal;
        field.J_Apm = 2 .* cross(normal, H, 2);
        field.illumination_model = 'none_all_points_evaluated';
    else
        field.J_Apm = [];
    end
    info = struct('algorithm', evaluated.evaluated_model, ...
        'backend', backend, 'precision', 'fp64', ...
        'elapsed_seconds', toc(started), ...
        'normalization_constant', evaluated.norm_const, ...
        'target_power_w', evaluated.target_power);
end

function validate_source(source)
    required = {'position_xyz_m', 'rotation_local_to_global', ...
        'taper_db', 'taper_angle_deg', 'polarization'};
    if ~isstruct(source) || ~all(isfield(source, required))
        error('gaussian_source:Source', 'Gaussian source fields are incomplete.');
    end
    position = double(source.position_xyz_m);
    rotation = double(source.rotation_local_to_global);
    if numel(position) ~= 3 || any(~isfinite(position)) || ...
            ~isequal(size(rotation), [3, 3]) || any(~isfinite(rotation(:))) || ...
            norm(rotation.' * rotation - eye(3), 'fro') > 1e-8
        error('gaussian_source:Source', 'Source pose is invalid.');
    end
end

function validate_phys(phys)
    if ~isstruct(phys) || ~all(isfield(phys, {'k', 'eta_0_imp'}))
        error('gaussian_source:Phys', 'phys requires k and eta_0_imp.');
    end
end

function value = normalize_rows(value)
    lengths = sqrt(sum(value.^2, 2));
    if any(~isfinite(value(:))) || any(lengths <= 0)
        error('gaussian_source:Target', 'Target normals must be finite and nonzero.');
    end
    value = bsxfun(@rdivide, value, lengths);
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
