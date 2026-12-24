function [result, info] = field_combine_cuda_dispatch( ...
        field_stack, coefficients, options, precision)
%FIELD_COMBINE_CUDA_DISPATCH Solver-local CUDA coherent summation.
started = tic;
values = complex(double(field_stack));
coefficients = complex(double(coefficients(:)));
if isempty(values) || isempty(coefficients)
    error('field_combine:EmptyInput', ...
        'Fields and coefficients must be nonempty.');
end
original_size = size(values);
single_coefficient_matrix = ismatrix(values) && numel(coefficients) == 1;
if single_coefficient_matrix
    output_size = original_size;
    values = values(:);
else
    item_count = size(values, ndims(values));
    if item_count ~= numel(coefficients)
        error('field_combine:SizeMismatch', ...
            'The last field dimension must equal the coefficient count.');
    end
    output_size = size(values);
    output_size(end) = [];
    if isscalar(output_size), output_size = [output_size, 1]; end
    values = reshape(values, [], item_count);
end

solver_root = fileparts(fileparts(mfilename('fullpath')));
cuda_root = drd_combine.resource_path(solver_root, 'backends', 'cuda');
if exist('OCTAVE_VERSION', 'builtin') ~= 0
    binary_root = drd_combine.resource_path(cuda_root, 'bin', 'octave');
else
    binary_root = drd_combine.resource_path(cuda_root, 'bin', 'matlab');
end

implementation = 'field_combine_cuda_mex';
library = drd_combine.resource_path(cuda_root, 'bin', 'field_combine_cuda_backend.dll');
if drd_combine.native('exists', 'core/field_combine_cuda_dispatch.m', implementation, 'file') == 0 || drd_combine.native('exists', 'core/field_combine_cuda_dispatch.m', library, 'file') ~= 2
    error('field_combine:CUDABackendMissing', ...
        'Build the solver-local backend with build_field_combine_cuda.');
end
precision_code = code_for_precision(precision);
[payload, real_components, imag_components, exponent, timing] = drd_combine.native('call', 'core/field_combine_cuda_dispatch.m',  ...
    implementation, library, values, coefficients, precision_code);
payload = reshape(payload, output_size);
result = struct('payload', payload, ...
    'kind', option(options, 'kind', 'field'));
if strcmp(precision, 'fp64_scaled') && ...
        logical(option(options, 'return_scaled_output', false))
    result.payload_mantissa_exponent = struct( ...
        'mantissa', reshape(complex(real_components(:, 1), ...
        imag_components(:, 1)), output_size), ...
        'exponent2', reshape(double(exponent), output_size));
    result.scaled_format = 'BASE2_SCALED_COMPLEX_FP64';
elseif any(strcmp(precision, {'double_double', 'quad_double'})) && ...
        logical(option(options, 'return_precision_components', false))
    limb_count = precision_code;
    component_size = [output_size, limb_count];
    result.payload_precision_components = struct( ...
        'real_components', reshape(real_components(:, 1:limb_count), ...
        component_size), ...
        'imag_components', reshape(imag_components(:, 1:limb_count), ...
        component_size), ...
        'value_size', output_size, 'component_count', limb_count);
    if limb_count == 2
        result.precision_format = 'COMPLEX_DOUBLE_DOUBLE';
    else
        result.precision_format = 'COMPLEX_QUAD_DOUBLE';
    end
end
info = struct('algorithm', 'coherent_sum', 'backend', 'cuda', ...
    'precision', precision, 'elapsed_seconds', toc(started), ...
    'backend_info', struct('implementation', 'native_cuda', ...
    'kernel_seconds', timing(1), 'output_count', timing(2), ...
    'item_count', timing(3), 'precision_propagated', true));
end

function value = code_for_precision(precision)
switch precision
    case 'fp64_compat', value = 0;
    case 'fp64_scaled', value = 1;
    case 'double_double', value = 2;
    case 'quad_double', value = 4;
    otherwise
        error('field_combine:CUDAPrecision', ...
            'CUDA precision %s is not implemented.', precision);
end
end

function value = option(options, name, fallback)
value = fallback;
if isstruct(options) && isfield(options, name) && ~isempty(options.(name))
    value = options.(name);
end
end
