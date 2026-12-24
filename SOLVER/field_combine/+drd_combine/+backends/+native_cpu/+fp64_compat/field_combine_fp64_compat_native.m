function [result, info] = field_combine_fp64_compat_native( ...
        field_stack, coefficients, phys, options)
%FIELD_COMBINE_FP64_COMPAT_NATIVE Native OpenMP coherent FP64 sum.
if nargin < 3, phys = struct(); end %#ok<NASGU>
if nargin < 4 || isempty(options), options = struct(); end
started = tic;
[values, original_size, reshape_output] = backend_values(field_stack, coefficients);
implementation = activate_binary('field_combine_fp64_compat_mex', ...
    'field_combine_fp64_compat_oct');
payload = drd_combine.native('call', 'backends/native_cpu/fp64_compat/field_combine_fp64_compat_native.m', implementation, values, complex(double(coefficients(:))), true);
if reshape_output, payload = reshape(payload, original_size); end
result = struct('payload', payload, 'kind', option(options, 'kind', 'field'));
info = struct('algorithm', 'coherent_sum', 'backend', ...
    'native_cpu_openmp', 'precision', 'fp64_compat', ...
    'elapsed_seconds', toc(started));
end

function implementation = activate_binary(matlab_name, octave_name)
root = fileparts(mfilename('fullpath'));
if exist('OCTAVE_VERSION', 'builtin') ~= 0

    implementation = octave_name;
else

    implementation = matlab_name;
end
if drd_combine.native('exists', 'backends/native_cpu/fp64_compat/field_combine_fp64_compat_native.m', implementation, 'file') == 0
    error('field_combine:NativeBackendMissing', ...
        'Build the solver-local native FP64 backend first.');
end
end

function [values, original_size, reshape_output] = ...
        backend_values(field_stack, coefficients)
values = complex(double(field_stack));
original_size = size(values);
reshape_output = ismatrix(values) && numel(coefficients) == 1;
if reshape_output, values = values(:); end
end

function value = option(options, name, fallback)
value = fallback;
if isstruct(options) && isfield(options, name) && ~isempty(options.(name))
    value = options.(name);
end
end
