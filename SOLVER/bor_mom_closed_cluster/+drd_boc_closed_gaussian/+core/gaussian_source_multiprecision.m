function [field, info] = gaussian_source_multiprecision( ...
        source, target, phys, options, precision)
%GAUSSIAN_SOURCE_MULTIPRECISION Validated common QD/MPFR entry path.
if nargin < 4 || isempty(options), options = struct(); end
if ~isfield(options,'backend_function') || isempty(options.backend_function)
    if isnumeric(target), target=struct('xyz_m',target); end
    if strcmp(precision,'mpfr')
        options.backend='native_cpu';
        [field,info]=drd_boc_closed_gaussian.core.gaussian_precision_compiled(source,target,phys,options,precision);
    else
        [field,info]=drd_boc_closed_gaussian.core.gaussian_precision_mcode_core(source,target,phys,options,precision);
    end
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
if ~isequal(size(rotation), [3, 3]) || ...
        norm(rotation.' * rotation - eye(3), 'fro') > 1e-8
    error('gaussian_source:Source', 'Source rotation is invalid.');
end
position = reshape(double(source.position_xyz_m), 1, 3);
distance = sqrt(sum(bsxfun(@minus, xyz, position).^2, 2));
if numel(position) ~= 3 || any(~isfinite(position)) || any(distance <= 0)
    error('gaussian_source:Target', ...
        'Source position is invalid or a target lies at the feed origin.');
end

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

polarization = lower(char(source.polarization));
aliases = struct('horizontal', 'linear_x', ...
    'horizontal_linear', 'linear_x', 'vertical', 'linear_y', ...
    'vertical_linear', 'linear_y', 'right_hand_circular', 'rhcp', ...
    'left_hand_circular', 'lhcp');
if isfield(aliases, polarization)
    polarization = aliases.(polarization);
end
allowed = {'linear_x', 'linear_y', 'rhcp', 'lhcp'};
polarization_index = find(strcmp(allowed, polarization), 1);
if isempty(polarization_index)
    error('gaussian_source:Polarization', 'Unsupported polarization.');
end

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
end
started = tic;
[E,H,J,detail]=options.backend_function(source,xyz,normal, ...
    calculate_current,far,polarization_index,phys,options);
field = struct('xyz_m', xyz, 'E_Vpm', E, 'H_Apm', H, 'J_Apm', J, ...
    'evaluated_model', detail.evaluated_model, ...
    'time_convention', 'exp(+j*omega*t)');
if calculate_current
    field.normal_xyz = normal;
    field.illumination_model = 'none_all_points_evaluated';
else
    field.J_Apm = [];
end
component_fields = {'E_precision_components', ...
    'H_precision_components', 'J_precision_components'};
if logical(option(options, 'return_precision_components', false))
    field.precision_format = precision_format(precision);
    for component_index = 1:numel(component_fields)
        name = component_fields{component_index};
        if isfield(detail, name) && ...
                (~strcmp(name, 'J_precision_components') || calculate_current)
            field.(name) = detail.(name);
        end
    end
end
info = struct('algorithm', detail.evaluated_model, ...
    'backend', detail.backend, 'precision', precision, ...
    'precision_scope', 'full_precision_propagation', ...
    'elapsed_seconds', toc(started), ...
    'normalization_constant', detail.normalization_constant, ...
    'target_power_w', double(option(source, 'radiated_power_w', 4 .* pi)), ...
    'backend_info', detail);
if isfield(detail, 'unnormalized_power_w')
    info.unnormalized_power_w = detail.unnormalized_power_w;
end
if isfield(detail, 'normalization_precision_components')
    info.normalization_precision_components = ...
        detail.normalization_precision_components;
end
if isfield(detail, 'unnormalized_power_precision_components')
    info.unnormalized_power_precision_components = ...
        detail.unnormalized_power_precision_components;
end
end

function value = precision_format(precision)
if strcmp(precision, 'double_double')
    value = 'COMPLEX_DOUBLE_DOUBLE';
elseif strcmp(precision, 'quad_double')
    value = 'COMPLEX_QUAD_DOUBLE';
else
    value = upper(precision);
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
