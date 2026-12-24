function [field, info] = gaussian_source(source, target, phys, options)
% source.phase_reference: standard_180 (default) or drd_legacy. Fields use +jwt.
% Public precision boundary; physical kernels and backend selection follow below.
if nargin<1 || isempty(source), source=struct(); end
if nargin<2 || isempty(target), target=struct(); end
if nargin<3 || isempty(phys), phys=struct(); end
if nargin<4 || isempty(options), options=struct(); end
reference='standard_180';
if isfield(source,'phase_reference')
    reference=source.phase_reference;
    if isstring(reference)&&isscalar(reference),reference=char(reference);end
end
if ~ischar(reference)||~isrow(reference)||~any(strcmp(reference,{'standard_180','drd_legacy'}))
    error('gaussian_source:PhaseReference','Use source.phase_reference = standard_180 or drd_legacy.');
end
if isfield(options,'phase_reference')
    error('gaussian_source:PhaseReference','Set phase_reference on the source, not in options.');
end
for item={source,options}
    if isfield(item{1},'time_convention') && ...
            ~any(strcmp(item{1}.time_convention,{'exp(+j*omega*t)','exp(+iwt)','exp(+jwt)'}))
        error('gaussian_source:TimeConvention','Gaussian fields use exp(+j*omega*t). A phase reversal is not conjugation.');
    end
end
% All physical kernels (including callbacks) return the same native reference.
if isfield(source,'phase_reference'),source=rmfield(source,'phase_reference');end
requested='fp64_compat';if isfield(options,'precision'),requested=options.precision;end
requested=drd_boc_closed_gaussian.core.precision_io('mode',requested);
options.precision=requested;compute=requested;
conversion_started=tic;
[args,input_conversion]=drd_boc_closed_gaussian.core.precision_io('inputs',compute,{source,target,phys,options},options);
source=args{1};
target=args{2};
phys=args{3};
options=args{4};
input_conversion.elapsed_seconds=toc(conversion_started);
[field,info]=evaluate(source,target,phys,options);
if strcmp(reference,'standard_180')
    % Negate every limb exactly. Do not reconstruct a scaled field via FP64.
    for pair={'E_Vpm','H_Apm','J_Apm'}
        name=pair{1};
        if isfield(field,name),field.(name)=-field.(name);end
        key=[name(1) '_precision_components'];
        if isfield(field,key)&&~isempty(field.(key))
            field.(key).real_components=-field.(key).real_components;
            field.(key).imag_components=-field.(key).imag_components;
        end
        key=[name(1) '_mantissa_exponent'];
        if isfield(field,key)&&~isempty(field.(key))
            field.(key).mantissa=-field.(key).mantissa;
        end
    end
end
field.phase_reference=reference;
info.phase_reference=reference;
info.time_convention='exp(+j*omega*t)';
input_conversion.requested_precision=requested;
info.precision_io=input_conversion;
info.compute_precision=compute;
info.output_precision=compute;
end

function [field, info] = evaluate(source, target, phys, options)
%GAUSSIAN_SOURCE Public precision-dispatching solver entry point.
if nargin < 1, source = struct(); end
if nargin < 2, target = struct(); end
if nargin < 3, phys = struct(); end
if nargin < 4 || isempty(options), options = struct(); end
precision = precision_mode(options);
if ~strcmp(precision, 'fp64_compat')
    options.return_precision_components = true;
    options.return_scaled_output = true;
end
custom_backend=isfield(options,'backend_function') && ~isempty(options.backend_function);
options = configure_backend(options, precision);
if ~strcmp(precision,'fp64_compat') && ~custom_backend
    if isnumeric(target), target=struct('xyz_m',target); end
    if strcmp(options.backend,'mcode_serial')
        [field,info]=drd_boc_closed_gaussian.core.gaussian_precision_mcode_core(source,target,phys,options,precision);
    else
        [field,info]=drd_boc_closed_gaussian.core.gaussian_precision_compiled(source,target,phys,options,precision);
    end
    return;
end
if ~strcmp(precision,'fp64_compat')
    drd_boc_closed_gaussian.core.gaussian_validate_parameter_transport(source,target,phys);
end
switch precision
    case 'fp64_compat'
        [field, info] = drd_boc_closed_gaussian.backends.mcode.fp64_compat.gaussian_source_fp64_compat( ...
            source, target, phys, options);
    case 'fp64_scaled'
        [field, info] = drd_boc_closed_gaussian.backends.mcode.fp64_scaled.gaussian_source_fp64_scaled( ...
            source, target, phys, options);
    case 'double_double'
        [field, info] = drd_boc_closed_gaussian.backends.mcode.double_double.gaussian_source_double_double( ...
            source, target, phys, options);
    case 'quad_double'
        [field, info] = drd_boc_closed_gaussian.backends.mcode.quad_double.gaussian_source_quad_double( ...
            source, target, phys, options);
    case 'mpfr'
        [field, info] = drd_boc_closed_gaussian.backends.native_cpu.mpfr.gaussian_source_mpfr( ...
            source, target, phys, options);
    otherwise
        error('gaussian_source:PrecisionUnavailable', ...
            'Precision %s is not installed for gaussian_source.', precision);
end

function options = configure_backend(options, precision)
root = fileparts(mfilename('fullpath'));
if isfield(options, 'backend_function') && ~isempty(options.backend_function)
    return;
end
backend = option_text(options, 'backend', 'mcode_serial');
serial_backends = {'mcode_serial', 'serial_mcode', 'mcode', 'serial'};
native_backends = {'native_cpu', 'native_cpu_serial', ...
    'native_cpu_parallel', 'openmp'};
cuda_backends = {'cuda', 'cuda_fp64', 'cuda_mixed'};
if any(strcmp(precision, {'fp64_compat', 'fp64_scaled'}))
    if any(strcmp(backend, serial_backends))
        options.backend = 'mcode_serial';
        return;
    end
    if any(strcmp(backend, native_backends))

        options.backend = 'native_cpu';
        if strcmp(precision, 'fp64_compat')
            options.backend_function = @drd_boc_closed_gaussian.backends.native_cpu.fp64_compat.gaussian_source_fp64_compat_native;
        else
            options.backend_function = @drd_boc_closed_gaussian.backends.native_cpu.fp64_scaled.gaussian_source_fp64_scaled_native;
        end
        return;
    end
    if any(strcmp(backend, cuda_backends))

        options.backend = 'cuda';
        if strcmp(precision, 'fp64_compat')
            options.backend_function = @drd_boc_closed_gaussian.backends.cuda.fp64_compat.gaussian_source_cuda_fp64_compat;
        else
            options.backend_function = @drd_boc_closed_gaussian.backends.cuda.fp64_scaled.gaussian_source_cuda_fp64_scaled;
        end
        return;
    end
    error('gaussian_source:BackendUnavailable', ...
        'Backend %s is not implemented for %s.', backend, precision);
end
if any(strcmp(precision, {'double_double', 'quad_double'}))
    if any(strcmp(backend, serial_backends))
        options.backend = 'mcode_serial';
        return;
    end
    if any(strcmp(backend, native_backends))

        options.backend = 'native_cpu';
        options.backend_function = @drd_boc_closed_gaussian.backends.native_cpu.quad_double.gaussian_source_qd_native;
        return;
    end
    if any(strcmp(backend, cuda_backends))

        options.backend = 'cuda';
        if strcmp(precision, 'double_double')
            options.backend_function = @drd_boc_closed_gaussian.backends.cuda.double_double.gaussian_source_cuda_double_double;
        else
            options.backend_function = @drd_boc_closed_gaussian.backends.cuda.quad_double.gaussian_source_cuda_quad_double;
        end
        return;
    end
    error('gaussian_source:BackendUnavailable', ...
        'Backend %s is not implemented for %s.', backend, precision);
end
if strcmp(precision, 'mpfr')
    if isfield(options, 'backend') && ~isempty(options.backend) && ...
            ~any(strcmp(backend, native_backends))
        error('gaussian_source:BackendUnavailable', ...
            'MPFR is available only with backend native_cpu.');
    end

    options.backend = 'native_cpu';
    options.backend_function = @drd_boc_closed_gaussian.backends.native_cpu.mpfr.gaussian_source_mpfr_native;
    return;
end
error('gaussian_source:PrecisionUnavailable', ...
    'Precision %s is not installed.', precision);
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
