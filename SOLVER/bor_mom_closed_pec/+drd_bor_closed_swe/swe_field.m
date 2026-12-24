function [result, info] = swe_field(swe_model, target, phys, options)
% Public precision boundary; physical kernels and backend selection follow below.
if nargin<1 || isempty(swe_model), swe_model=struct(); end
if nargin<2 || isempty(target), target=struct(); end
if nargin<3 || isempty(phys), phys=struct(); end
if nargin<4 || isempty(options), options=struct(); end
requested='fp64_compat';if isfield(options,'precision'),requested=options.precision;end
requested=drd_bor_closed_swe.core.precision_io('mode',requested);
options.precision=requested;compute=requested;
conversion_started=tic;
[args,input_conversion]=drd_bor_closed_swe.core.precision_io('inputs',compute,{swe_model,target,phys,options},options);
swe_model=args{1};
target=args{2};
phys=args{3};
options=args{4};
input_conversion.elapsed_seconds=toc(conversion_started);
[result,info]=evaluate(swe_model,target,phys,options);
input_conversion.requested_precision=requested;
info.precision_io=input_conversion;
info.compute_precision=compute;
info.output_precision=compute;
end

function [result, info] = evaluate(swe_model, target, phys, options)
%SWE_FIELD Public precision-dispatching solver entry point.
if nargin < 1, swe_model = struct(); end
if nargin < 2, target = struct(); end
if nargin < 3, phys = struct(); end
if nargin < 4 || isempty(options), options = struct(); end
started=tic;
precision = precision_mode(options);
options.precision = precision;
requested_backend=option_text(options,'backend','serial_mcode');
options = configure_backend(options, precision);
options.native_worker_count=worker_count(options);
if any(strcmp(requested_backend,{'native_cpu_serial','cpu_serial'}))
    if options.native_worker_count>1, error('swe_field:WorkerCount','The serial native backend requires at most one worker.'); end
    options.native_worker_count=1;
end
switch precision
    case 'fp64_compat'
        [result, info] = drd_bor_closed_swe.backends.mcode.fp64_compat.swe_field_fp64_compat( ...
            swe_model, target, phys, options);
    case 'fp64_scaled'
        [result, info] = drd_bor_closed_swe.core.swe_field_multiprecision( ...
            swe_model, target, phys, options, precision);
    case 'double_double'
        [result, info] = drd_bor_closed_swe.backends.mcode.double_double.swe_field_double_double( ...
            swe_model, target, phys, options);
    case 'quad_double'
        [result, info] = drd_bor_closed_swe.backends.mcode.quad_double.swe_field_quad_double( ...
            swe_model, target, phys, options);
    case 'mpfr'
        [result, info] = drd_bor_closed_swe.backends.native_cpu.mpfr.swe_field_mpfr( ...
            swe_model, target, phys, options);
    otherwise
        error('swe_field:PrecisionUnavailable', ...
            'Precision %s is not installed for swe_field.', precision);
end
info.elapsed_seconds=toc(started);

function n=worker_count(options)
n=0;
for key={'worker_count','threads'}
    if ~isfield(options,key{1}), continue; end
    value=options.(key{1});
    if ~isnumeric(value) || ~isreal(value) || ~isscalar(value) || ~isfinite(value) || ...
            value<0 || value~=fix(value) || value>double(intmax('int32'))
        error('swe_field:WorkerCount','worker_count and threads must be integers from 0 to intmax(int32).');
    end
    if strcmp(key{1},'threads') && isfield(options,'worker_count') && value~=options.worker_count
        error('swe_field:WorkerCount','worker_count and threads must agree.');
    end
    n=double(value);
end
end

function options = configure_backend(options, precision)
root = fileparts(mfilename('fullpath'));
backend = option_text(options, 'backend', 'serial_mcode');
if (isfield(options, 'backend_function') && ...
        ~isempty(options.backend_function)) || ...
        (isfield(options, 'point_evaluator_function') && ...
        ~isempty(options.point_evaluator_function))
    return;
end

serial_backends = {'serial_mcode', 'mcode_serial', 'mcode', 'serial'};
native_backends = {'native_cpu', 'native_cpu_serial', ...
    'native_cpu_parallel', 'openmp'};
cuda_backends = {'cuda', 'cuda_fp64', 'cuda_mixed'};

if strcmp(precision, 'mpfr')
    if isfield(options, 'backend') && ~isempty(options.backend) && ...
            ~any(strcmp(backend, native_backends))
        error('swe_field:BackendUnavailable', ...
            'MPFR is available only with backend native_cpu.');
    end

    options.backend = 'native_cpu';
    options.point_evaluator_function = @drd_bor_closed_swe.backends.native_cpu.mpfr.swe_field_mpfr_native_points;
    return;
end

if any(strcmp(backend, serial_backends))
    options.backend = 'serial_mcode';
    if any(strcmp(precision, {'fp64_scaled', 'double_double', 'quad_double'}))
        options.point_evaluator_function = @drd_bor_closed_swe.core.swe_field_expansion_core;
    end
    return;
end

if any(strcmp(backend, native_backends))
    options.backend = 'native_cpu';
    if strcmp(precision, 'fp64_compat')

        options.point_evaluator_function = @drd_bor_closed_swe.backends.native_cpu.fp64_compat.swe_native.swe_field_native_points;
        options.swe_point_backend = backend;
    elseif strcmp(precision, 'fp64_scaled')

        options.point_evaluator_function = ...
            @drd_bor_closed_swe.backends.native_cpu.fp64_scaled.swe_field_fp64_scaled_native_points;
    elseif any(strcmp(precision, {'double_double', 'quad_double'}))

        options.point_evaluator_function = @drd_bor_closed_swe.backends.native_cpu.quad_double.swe_field_qd_native_points;
    else
        error('swe_field:BackendUnavailable', ...
            'Backend native_cpu is not implemented for %s.', precision);
    end
    return;
end

if any(strcmp(backend, {'prepared_cuda', 'cuda_prepared'}))
    if ~strcmp(precision, 'fp64_compat')
        error('swe_field:BackendUnavailable', ...
            'prepared_cuda is available only for fp64_compat.');
    end

    operation = option_text(options, 'operation', 'near');
    options.backend = 'cuda';
    if any(strcmp(operation, {'far', 'far_pattern'}))
        options.backend_function = @drd_bor_closed_swe.backends.cuda.fp64_compat.swe_prepared_cuda.swe_prepared_cuda_farfield;
    else
        options.point_evaluator_function = @drd_bor_closed_swe.backends.cuda.fp64_compat.swe_prepared_cuda.swe_prepared_cuda_points;
    end
    return;
end

if any(strcmp(backend, cuda_backends))
    options.backend = 'cuda';
    if strcmp(precision, 'fp64_compat')

        options.point_evaluator_function = @drd_bor_closed_swe.backends.cuda.fp64_compat.swe_native.swe_field_native_points;
        options.swe_point_backend = 'cuda';
    elseif any(strcmp(precision, ...
            {'fp64_scaled', 'double_double', 'quad_double'}))

        if strcmp(precision, 'fp64_scaled')
            options.point_evaluator_function = @drd_bor_closed_swe.backends.cuda.fp64_scaled.swe_field_cuda_fp64_scaled;
        elseif strcmp(precision, 'double_double')
            options.point_evaluator_function = @drd_bor_closed_swe.backends.cuda.double_double.swe_field_cuda_double_double;
        else
            options.point_evaluator_function = @drd_bor_closed_swe.backends.cuda.quad_double.swe_field_cuda_quad_double;
        end
    else
        error('swe_field:BackendUnavailable', ...
            'Backend CUDA is not implemented for %s.', precision);
    end
    return;
end

error('swe_field:BackendUnavailable', ...
    'Backend %s is not implemented for %s.', backend, precision);
end

function value = option_text(options, name, fallback)
value = fallback;
if isfield(options, name) && ~isempty(options.(name))
    value = lower(strtrim(char(options.(name))));
end
end
end

function mode = precision_mode(options)
mode = 'fp64_compat';
if isfield(options, 'precision') && ~isempty(options.precision)
    mode = lower(strtrim(char(options.precision)));
end
aliases = struct('fp64', 'fp64_compat', 'fp64_compact', 'fp64_compat', ...
    'scaled', 'fp64_scaled', 'dd', 'double_double', 'qd', 'quad_double');
if isfield(aliases, mode), mode = aliases.(mode); end
end
