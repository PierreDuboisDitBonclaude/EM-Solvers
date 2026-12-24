function [field, info] = gaussian_source_fp64_compat_native( ...
        source, target, phys, options)
%GAUSSIAN_SOURCE_FP64_COMPAT_NATIVE OpenMP established Gaussian model.
if nargin < 4 || isempty(options), options = struct(); end
if isstruct(target)
    xyz = double(target.xyz_m);
else
    xyz = double(target);
    target = struct('xyz_m', xyz);
end
evaluation = lower(char(option(options, 'evaluation', 'near')));
far = strcmp(evaluation, 'far') || is_far_model(source);
polarization = polarization_index(source.polarization);
calculate_current = logical(option(options, 'calculate_current', ...
    isfield(target, 'normal_xyz') && ~isempty(target.normal_xyz)));
normal = zeros(size(xyz));
if calculate_current
    normal = double(target.normal_xyz);
end

root = fileparts(mfilename('fullpath'));
if exist('OCTAVE_VERSION', 'builtin') ~= 0

    implementation = 'gaussian_fp64_compat_oct';
else

    implementation = 'gaussian_fp64_compat_mex';
end
if drd_boc_closed_gaussian.native('exists', 'backends/native_cpu/fp64_compat/gaussian_source_fp64_compat_native.m', implementation, 'file') == 0
    error('gaussian_source:BackendMissing', ...
        'Build the solver-local backend with build_gaussian_fp64_compat.');
end
[nodes, weights] = drd_boc_closed_gaussian.core.lgwt(128, -1, 1);
started = tic;
[E, H, J, normalization, unnormalized_power] = drd_boc_closed_gaussian.native('call', 'backends/native_cpu/fp64_compat/gaussian_source_fp64_compat_native.m', implementation, ...
    xyz, reshape(double(source.position_xyz_m), 1, 3), ...
    double(source.rotation_local_to_global), double(source.taper_db), ...
    double(source.taper_angle_deg), polarization, far, double(phys.k), ...
    double(phys.eta_0_imp), double(option(source, 'radiated_power_w', ...
    4 .* pi)), normal, double(nodes(:)), double(weights(:)), ...
    calculate_current);
field = struct('xyz_m', xyz, 'E_Vpm', E, 'H_Apm', H, 'J_Apm', J, ...
    'evaluated_model', model_name(far), ...
    'time_convention', 'exp(+j*omega*t)');
if calculate_current
    field.normal_xyz = normalize_rows(normal);
    field.illumination_model = 'none_all_points_evaluated';
else
    field.J_Apm = [];
end
info = struct('algorithm', model_name(far), ...
    'backend', 'native_cpu_openmp', 'precision', 'fp64', ...
    'elapsed_seconds', toc(started), ...
    'normalization_constant', normalization, ...
    'unnormalized_power_w', unnormalized_power, ...
    'target_power_w', double(option(source, 'radiated_power_w', 4 .* pi)), ...
    'backend_info', struct('implementation', ...
    'native_cpu_openmp_fp64_compat', 'parallel_execution', true));
info.backend_info.observed_openmp_threads=drd_boc_closed_gaussian.native('call', 'backends/native_cpu/fp64_compat/gaussian_source_fp64_compat_native.m', implementation);
end

function value = is_far_model(source)
value = false;
if isfield(source, 'field_model') && ~isempty(source.field_model)
    model = lower(char(source.field_model));
    value = any(strcmp(model, ...
        {'gaussian_farfield', 'farfield', 'gaussian_far'}));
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

function value = model_name(far)
if far, value = 'gaussian_farfield';
else, value = 'gaussian_nearfield_heras_csp';
end
end

function value = normalize_rows(value)
value = bsxfun(@rdivide, value, sqrt(sum(value .^ 2, 2)));
end

function value = option(input, name, fallback)
value = fallback;
if isstruct(input) && isfield(input, name) && ~isempty(input.(name))
    value = input.(name);
end
end
