function [field, info] = green_cuda_precision_dispatch( ...
        source, target, phys, options, precision)
%GREEN_CUDA_PRECISION_DISPATCH Native CUDA scaled/DD/QD Green transfer.
started = tic;
[source_xyz, source_current, source_weight] = validate_source(source);
[target_xyz, target_normal] = validate_target(target);
if any(strcmp(precision, {'double_double','quad_double'})) && ...
        isfield(target,'normal_xyz') && ~isempty(target.normal_xyz)
    target_normal = double(target.normal_xyz);
end
validate_phys(phys);
calculate_E = logical(option(options, 'calculate_electric', false));
calculate_H = logical(option(options, 'calculate_magnetic', true));
calculate_J = logical(option(options, 'calculate_current', true));
if calculate_J && isempty(target_normal)
    error('green_surface_transfer:TargetNormal', ...
        'target.normal_xyz is required when current output is requested.');
end
if calculate_J && ~calculate_H
    error('green_surface_transfer:Options', ...
        'Current output requires magnetic field output.');
end
if isempty(target_normal)
    target_normal = zeros(size(target_xyz));
end
if ~strcmp(text_option(options, 'algorithm', 'direct'), 'direct')
    error('green_surface_transfer:Algorithm', ...
        'CUDA precision backends support the direct Green sum.');
end

solver_root = fileparts(fileparts(mfilename('fullpath')));
cuda_root = drd_boc_closed_green.resource_path(solver_root, 'backends', 'cuda');
if exist('OCTAVE_VERSION', 'builtin') ~= 0
    binary_root = drd_boc_closed_green.resource_path(cuda_root, 'bin', 'octave');
else
    binary_root = drd_boc_closed_green.resource_path(cuda_root, 'bin', 'matlab');
end

implementation = 'green_cuda_precision_mex';
library = drd_boc_closed_green.resource_path(cuda_root, 'bin', ...
    'green_cuda_precision_backend.dll');
if drd_boc_closed_green.native('exists', 'core/green_cuda_precision_dispatch.m', implementation, 'file') == 0 || drd_boc_closed_green.native('exists', 'core/green_cuda_precision_dispatch.m', library, 'file') ~= 2
    error('green_surface_transfer:CUDABackendMissing', ...
        ['Build the solver-local precision backend with ', ...
         'build_green_cuda_precision.']);
end
precision_code = code_for_precision(precision);
[source_component_real, source_component_imag, source_exponent] = ...
    source_precision_payload(source, precision, precision_code);
arguments = {library, source_xyz, source_current, source_weight, ...
    target_xyz, target_normal, phys.f, phys.k, phys.mu_0, ...
    calculate_E, calculate_H, calculate_J, precision_code};
if ~isempty(source_component_real)
    arguments = [arguments, {source_component_real, ...
        source_component_imag, source_exponent}];
end
[E, H, J, Er, Ei, Hr, Hi, Jr, Ji, Eexponent, Hexponent, ...
    Jexponent, timing] = drd_boc_closed_green.native('call', 'core/green_cuda_precision_dispatch.m', implementation, arguments{:}); %#ok<FVAL>
if ~calculate_E, E = []; end
if ~calculate_H, H = []; end
if ~calculate_J, J = []; end
field = struct('xyz_m', target_xyz, 'E_Vpm', E, 'H_Apm', H, ...
    'J_Apm', J, 'representation', 'full_finite_distance_field', ...
    'illumination_model', 'none_all_points_evaluated', ...
    'time_convention', 'exp(+j*omega*t)');
if strcmp(precision, 'fp64_scaled') && ...
        logical(option(options, 'return_scaled_output', false))
    field.scaled_format = 'BASE2_SCALED_COMPLEX_FP64';
    if calculate_E
        field.E_mantissa_exponent = scaled_payload( ...
            Er(:, 1:3), Ei(:, 1:3), Eexponent);
    end
    if calculate_H
        field.H_mantissa_exponent = scaled_payload( ...
            Hr(:, 1:3), Hi(:, 1:3), Hexponent);
    end
    if calculate_J
        field.J_mantissa_exponent = scaled_payload( ...
            Jr(:, 1:3), Ji(:, 1:3), Jexponent);
    end
elseif any(strcmp(precision, {'double_double', 'quad_double'})) && ...
        logical(option(options, 'return_precision_components', false))
    limb_count = precision_code;
    field.precision_format = precision_format(limb_count);
    if calculate_E
        field.E_precision_components = expansion_payload( ...
            Er, Ei, size(target_xyz, 1), limb_count);
    end
    if calculate_H
        field.H_precision_components = expansion_payload( ...
            Hr, Hi, size(target_xyz, 1), limb_count);
    end
    if calculate_J
        field.J_precision_components = expansion_payload( ...
            Jr, Ji, size(target_xyz, 1), limb_count);
    end
end
info = struct('algorithm', 'direct', 'backend', 'cuda', ...
    'precision', precision, 'source_point_count', size(source_xyz, 1), ...
    'target_point_count', size(target_xyz, 1), ...
    'elapsed_seconds', toc(started), 'backend_info', struct( ...
    'implementation', 'native_cuda', 'kernel_seconds', timing(1), ...
    'source_point_count', timing(2), 'target_point_count', timing(3), ...
    'precision_propagated', true));
end

function payload = scaled_payload(real_part, imag_part, exponent)
payload = struct('mantissa', complex(real_part, imag_part), ...
    'exponent2', double(exponent));
end

function payload = expansion_payload(real_part, imag_part, count, limbs)
shape = [count, 3, limbs];
payload = struct('real_components', ...
    reshape(real_part(:, 1:(3 * limbs)), shape), ...
    'imag_components', reshape(imag_part(:, 1:(3 * limbs)), shape), ...
    'component_count', limbs);
end

function value = precision_format(limbs)
if limbs == 2
    value = 'COMPLEX_DOUBLE_DOUBLE';
else
    value = 'COMPLEX_QUAD_DOUBLE';
end
end

function [real_part, imag_part, exponent] = ...
        source_precision_payload(source, precision, limbs)
real_part = [];
imag_part = [];
exponent = [];
if strcmp(precision, 'fp64_scaled')
    if ~isfield(source, 'J_mantissa_exponent') || ...
            isempty(source.J_mantissa_exponent)
        return;
    end
    payload = source.J_mantissa_exponent;
    if ~isstruct(payload) || ...
            ~all(isfield(payload, {'mantissa', 'exponent2'})) || ...
            ~isequal(size(payload.mantissa), size(source.J_Apm)) || ...
            ~isequal(size(payload.exponent2), size(source.J_Apm))
        error('green_surface_transfer:SourcePrecision', ...
            'Scaled source-current payload is inconsistent.');
    end
    real_part = real(payload.mantissa);
    imag_part = imag(payload.mantissa);
    exponent = int64(payload.exponent2);
    return;
end
if ~isfield(source, 'J_precision_components') || ...
        isempty(source.J_precision_components)
    return;
end
payload = source.J_precision_components;
if ~isstruct(payload) || ...
        ~all(isfield(payload, {'real_components', ...
            'imag_components', 'component_count'})) || ...
        payload.component_count ~= limbs || ...
        ~isequal(size(payload.real_components), ...
            [size(source.J_Apm), limbs]) || ...
        ~isequal(size(payload.imag_components), ...
            [size(source.J_Apm), limbs])
    error('green_surface_transfer:SourcePrecision', ...
        'Source-current precision payload is inconsistent.');
end
real_part = payload.real_components;
imag_part = payload.imag_components;
exponent = int64(zeros(size(source.J_Apm)));
end

function value = code_for_precision(precision)
switch precision
    case 'fp64_scaled', value = 1;
    case 'double_double', value = 2;
    case 'quad_double', value = 4;
    otherwise
        error('green_surface_transfer:CUDAPrecision', ...
            'CUDA precision %s is not implemented here.', precision);
end
end

function [xyz, current, weight] = validate_source(source)
required = {'xyz_m', 'J_Apm', 'dS_m2'};
if ~isstruct(source) || ~all(isfield(source, required))
    error('green_surface_transfer:Source', ...
        'source.xyz_m, source.J_Apm and source.dS_m2 are required.');
end
xyz = double(source.xyz_m);
current = complex(double(source.J_Apm));
weight = double(source.dS_m2(:));
if isempty(xyz) || size(xyz, 2) ~= 3 || ...
        ~isequal(size(current), size(xyz)) || ...
        numel(weight) ~= size(xyz, 1) || any(~isfinite(xyz(:))) || ...
        any(~isfinite(real(current(:)))) || ...
        any(~isfinite(imag(current(:)))) || any(~isfinite(weight)) || ...
        any(weight <= 0)
    error('green_surface_transfer:Source', ...
        'Source arrays are inconsistent.');
end
end

function [xyz, normal] = validate_target(target)
if ~isstruct(target) || ~isfield(target, 'xyz_m')
    error('green_surface_transfer:Target', 'target.xyz_m is required.');
end
xyz = double(target.xyz_m);
normal = [];
if isempty(xyz) || size(xyz, 2) ~= 3 || any(~isfinite(xyz(:)))
    error('green_surface_transfer:Target', ...
        'Target points must be finite N-by-3 data.');
end
if isfield(target, 'normal_xyz') && ~isempty(target.normal_xyz)
    normal = double(target.normal_xyz);
    if ~isequal(size(normal), size(xyz)) || any(~isfinite(normal(:)))
        error('green_surface_transfer:Target', ...
            'Target normals must match target points.');
    end
    lengths = sqrt(sum(normal .^ 2, 2));
    if any(lengths <= 0)
        error('green_surface_transfer:Target', ...
            'Target normals must be nonzero.');
    end
    normal = bsxfun(@rdivide, normal, lengths);
end
end

function validate_phys(phys)
required = {'f', 'k', 'mu_0'};
if ~isstruct(phys) || ~all(isfield(phys, required)) || ...
        any(~isfinite([phys.f, phys.k, phys.mu_0]))
    error('green_surface_transfer:Phys', ...
        'phys requires finite f, k and mu_0.');
end
end

function value = text_option(options, name, fallback)
value = lower(strtrim(char(option(options, name, fallback))));
end

function value = option(input, name, fallback)
value = fallback;
if isstruct(input) && isfield(input, name) && ~isempty(input.(name))
    value = input.(name);
end
end
