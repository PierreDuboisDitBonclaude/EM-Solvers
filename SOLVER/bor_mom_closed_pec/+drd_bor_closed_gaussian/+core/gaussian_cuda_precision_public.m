function [field, info] = gaussian_cuda_precision_public( ...
        source, target, phys, options, precision)
%GAUSSIAN_CUDA_PRECISION_PUBLIC Validate and package a CUDA evaluation.
if ~strcmp(precision,'fp64_compat')
    if isnumeric(target), target=struct('xyz_m',target); end
    options.backend='cuda';
    [field,info]=drd_bor_closed_gaussian.core.gaussian_precision_compiled(source,target,phys,options,precision);
    return;
end
required(source, {'position_xyz_m', 'rotation_local_to_global', ...
    'taper_db', 'taper_angle_deg', 'polarization'});
required(phys, {'k', 'eta_0_imp'});
if isstruct(target)
    required(target, {'xyz_m'});
    xyz = double(target.xyz_m);
else
    xyz = double(target);
    target = struct('xyz_m', xyz);
end
if isempty(xyz) || size(xyz, 2) ~= 3 || any(~isfinite(xyz(:)))
    error('gaussian_source:Target', ...
        'Target points must be finite N-by-3 data.');
end
rotation = double(source.rotation_local_to_global);
position = reshape(double(source.position_xyz_m), 1, 3);
if numel(position) ~= 3 || any(~isfinite(position)) || ...
        ~isequal(size(rotation), [3, 3]) || ...
        norm(rotation.' * rotation - eye(3), 'fro') > 1e-8
    error('gaussian_source:Source', 'Source pose is invalid.');
end
distance = sqrt(sum(bsxfun(@minus, xyz, position) .^ 2, 2));
if any(distance <= 0)
    error('gaussian_source:Target', ...
        'A target point lies at the feed origin.');
end

far = evaluation_mode(source, options);
polarization = polarization_index(source.polarization);
calculate_current = logical(option(options, 'calculate_current', ...
    isfield(target, 'normal_xyz') && ~isempty(target.normal_xyz)));
normal = zeros(size(xyz));
if calculate_current
    if ~isfield(target, 'normal_xyz') || ...
            ~isequal(size(target.normal_xyz), size(xyz))
        error('gaussian_source:Target', ...
            'target.normal_xyz must match target.xyz_m.');
    end
    normal = double(target.normal_xyz);
    lengths = sqrt(sum(normal .^ 2, 2));
    if any(~isfinite(normal(:))) || any(lengths <= 0)
        error('gaussian_source:Target', ...
            'Target normals must be finite and nonzero.');
    end
end

started = tic;
[E, H, J, detail] = drd_bor_closed_gaussian.core.gaussian_cuda_precision_core( ...
    source, xyz, normal, calculate_current, far, polarization, ...
    phys, options, precision);
field = struct('xyz_m', xyz, 'E_Vpm', E, 'H_Apm', H, ...
    'J_Apm', J, 'evaluated_model', detail.evaluated_model, ...
    'time_convention', 'exp(+j*omega*t)');
if calculate_current
    field.normal_xyz = bsxfun(@rdivide, normal, lengths);
    field.illumination_model = 'none_all_points_evaluated';
else
    field.J_Apm = [];
end
info = struct('algorithm', detail.evaluated_model, ...
    'backend', 'cuda', 'precision', precision, ...
    'precision_scope', precision_scope(precision), ...
    'elapsed_seconds', toc(started), ...
    'normalization_constant', detail.normalization_constant, ...
    'unnormalized_power_w', detail.unnormalized_power_w, ...
    'target_power_w', double(option(source, ...
    'radiated_power_w', 4 .* pi)), ...
    'backend_info', detail.backend_info);
end

function far = evaluation_mode(source, options)
evaluation = lower(char(option(options, 'evaluation', 'near')));
if strcmp(evaluation, 'far')
    far = true;
elseif strcmp(evaluation, 'near')
    far = false;
else
    error('gaussian_source:Mode', 'Evaluation must be near or far.');
end
model = lower(char(option(source, 'field_model', ...
    'gaussian_nearfield_heras_csp')));
if any(strcmp(model, {'gaussian_farfield', 'farfield', 'gaussian_far'}))
    far = true;
end
end

function value = polarization_index(input)
input = lower(char(input));
if any(strcmp(input, {'linear_x', 'horizontal', 'horizontal_linear'}))
    value = 1;
elseif any(strcmp(input, {'linear_y', 'vertical', 'vertical_linear'}))
    value = 2;
elseif any(strcmp(input, {'rhcp', 'right_hand_circular'}))
    value = 3;
elseif any(strcmp(input, {'lhcp', 'left_hand_circular'}))
    value = 4;
else
    error('gaussian_source:Polarization', 'Unsupported polarization.');
end
end

function value = precision_scope(precision)
if strcmp(precision, 'fp64_compat')
    value = 'compatibility_calculation';
else
    value = 'full_mantissa_exponent_propagation';
end
end

function required(input, names)
if ~isstruct(input) || ~all(isfield(input, names))
    error('gaussian_source:Input', 'Required input field is missing.');
end
end

function value = option(input, name, fallback)
value = fallback;
if isstruct(input) && isfield(input, name) && ~isempty(input.(name))
    value = input.(name);
end
end
