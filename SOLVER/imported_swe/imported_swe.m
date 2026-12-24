function [models, report] = imported_swe(file_path, phys, options)
% Public precision boundary; physical kernels and backend selection follow below.
if nargin<1 || isempty(file_path), file_path=''; end
if nargin<2 || isempty(phys), phys=struct(); end
if nargin<3 || isempty(options), options=struct(); end
requested='fp64_compat';if isfield(options,'precision'),requested=options.precision;end
requested=drd_import.core.precision_io('mode',requested);
options.precision=requested;compute=requested;
original_file='';
if ischar(file_path)||(isstring(file_path)&&isscalar(file_path))
    [~,~,extension]=fileparts(char(file_path));
    if strcmpi(extension,'.mat')&&exist(file_path,'file')==2
        loaded=load(file_path);state=drd_import.core.precision_io('scan',loaded);
        if state.has_payload
            original_file=char(file_path);
            if isfield(loaded,'drd_feed_models'),file_path=loaded.drd_feed_models;
            elseif isfield(loaded,'drd_feed_field'),file_path=loaded.drd_feed_field;
            else,file_path=loaded;end
        end
    end
end
conversion_started=tic;
[args,input_conversion]=drd_import.core.precision_io('inputs',compute,{file_path,phys,options},options);
file_path=args{1};
phys=args{2};
options=args{3};
input_conversion.elapsed_seconds=toc(conversion_started);
[models,report]=evaluate(file_path,phys,options);
if ~isempty(original_file)
    [~,stem,extension]=fileparts(original_file);report.source_file=[stem extension];
    report.source_type='sampled sphere / Hansen MAT';
    for k=1:numel(models),models(k).source_file=original_file;end
end
input_conversion.requested_precision=requested;
report.precision_io=input_conversion;
report.compute_precision=compute;
report.output_precision=compute;
end

function [models, report] = evaluate(file_path, phys, options)
%IMPORTED_SWE Public precision-dispatching solver entry point.
if nargin < 1, file_path = ''; end
if nargin < 2, phys = struct(); end
if nargin < 3 || isempty(options), options = struct(); end
precision = precision_mode(options);
options.precision = precision;
options = resolve_backend_options(options);
options = configure_backend(options, precision);
switch precision
    case 'fp64_compat'
        [models, report] = drd_import.backends.mcode.fp64_compat.imported_swe_fp64_compat( ...
            file_path, phys, options);
    case 'fp64_scaled'
        [models, report] = drd_import.core.imported_swe_multiprecision( ...
            file_path, phys, options, precision);
    case 'double_double'
        [models, report] = drd_import.backends.mcode.double_double.imported_swe_double_double( ...
            file_path, phys, options);
    case 'quad_double'
        [models, report] = drd_import.backends.mcode.quad_double.imported_swe_quad_double( ...
            file_path, phys, options);
    case 'mpfr'
        [models, report] = drd_import.backends.native_cpu.mpfr.imported_swe_mpfr( ...
            file_path, phys, options);
    otherwise
        error('imported_swe:PrecisionUnavailable', ...
            'Precision %s is not installed for imported_swe.', precision);
end

function options = resolve_backend_options(options)
flat = backend_choice(options, 'backend');
legacy = backend_choice(options, 'analysis_backend');
if ~strcmp(flat, 'auto') && ~strcmp(legacy, 'auto') && ~strcmp(flat, legacy)
    error('imported_swe:BackendConflict', ...
        'options.backend (%s) contradicts options.analysis_backend (%s).', ...
        char(options.backend), char(options.analysis_backend));
end
if strcmp(flat, 'auto'), flat = legacy; end
options.analysis_backend = flat;
options.backend = flat;
end

function backend = backend_choice(options, name)
backend = 'auto';
if ~isfield(options, name) || isempty(options.(name)), return; end
value = options.(name);
if ~((ischar(value) && isrow(value)) || (isa(value, 'string') && isscalar(value)))
    error('imported_swe:Options', 'options.%s must be a backend name.', name);
end
backend = lower(strtrim(char(value)));
switch backend
    case {'serial', 'mcode', 'mcode_serial'}
        backend = 'serial_mcode';
    case {'openmp', 'native_cpu_parallel'}
        backend = 'native_cpu';
    case {'cuda_fp64', 'cuda_mixed'}
        backend = 'cuda';
    case 'parallel_cpu'
        backend = 'host_parallel';
end
end

function options = configure_backend(options, precision)
root = fileparts(mfilename('fullpath'));
backend = option_text(options, 'analysis_backend', 'auto');
if isfield(options, 'precision_backend_function') && ...
        ~isempty(options.precision_backend_function)
    return;
end
serial = {'serial_mcode', 'serial', 'mcode', 'mcode_serial'};
native = {'native_cpu', 'native_cpu_parallel', 'openmp'};
cuda = {'cuda', 'cuda_fp64', 'cuda_mixed'};

if any(strcmp(precision, {'fp64_scaled', 'double_double', 'quad_double'}))
    if strcmp(backend, 'auto')
        if strcmp(precision, 'fp64_scaled')
            backend = 'serial_mcode';
        else
            backend = 'native_cpu';
        end
    end
    if any(strcmp(backend, serial))
        options.analysis_backend = 'serial_mcode';
        options.precision_backend_function = ...
            @drd_import.core.imported_swe_expansion_core;
        return;
    elseif any(strcmp(backend, native))
        options.analysis_backend = 'native_cpu';

        if strcmp(precision, 'fp64_scaled')
            options.precision_backend_function = ...
                @drd_import.backends.native_cpu.fp64_scaled.imported_swe_fp64_scaled_native_analyze;
        else
            options.precision_backend_function = ...
                @drd_import.backends.native_cpu.quad_double.imported_swe_qd_native_analyze;
        end
        return;
    elseif any(strcmp(backend, cuda))
        options.analysis_backend = 'cuda';

        if strcmp(precision, 'fp64_scaled')
            options.precision_backend_function = ...
                @drd_import.backends.cuda.fp64_scaled.imported_swe_cuda_fp64_scaled;
        elseif strcmp(precision, 'double_double')
            options.precision_backend_function = ...
                @drd_import.backends.cuda.double_double.imported_swe_cuda_double_double;
        else
            options.precision_backend_function = ...
                @drd_import.backends.cuda.quad_double.imported_swe_cuda_quad_double;
        end
        return;
    end
    error('imported_swe:BackendUnavailable', ...
        'Backend %s is not implemented for %s.', backend, precision);
elseif strcmp(precision, 'mpfr')
    if strcmp(backend, 'auto'), backend = 'native_cpu'; end
    if ~any(strcmp(backend, native))
        error('imported_swe:BackendUnavailable', ...
            'MPFR is available only with backend native_cpu.');
    end

    options.analysis_backend = 'native_cpu';
    options.precision_backend_function = ...
        @drd_import.backends.native_cpu.mpfr.imported_swe_mpfr_native_analyze;
    return;
end
if ~strcmp(precision, 'fp64_compat'), return; end
if strcmp(backend, 'serial_mcode') || ...
        any(strcmp(backend, {'matlab_parallel', 'octave_parallel', ...
                             'host_parallel'}))
    return;
end
if strcmp(backend, 'cuda_fp64') || strcmp(backend, 'cuda')
    branch = 'cuda';
else
    branch = 'native_cpu';
end

end

function value = option_text(options, name, fallback)
value = fallback;
if isfield(options, name) && ~isempty(options.(name))
    value = lower(strtrim(char(options.(name))));
elseif isfield(options, 'backend') && ~isempty(options.backend)
    value = lower(strtrim(char(options.backend)));
end
end
end

function mode = precision_mode(options)
mode = 'fp64_compat';
if isfield(options, 'precision') && ~isempty(options.precision)
    mode = lower(strtrim(char(options.precision)));
end
aliases = struct('fp64', 'fp64_compat', 'fp64_compact', 'fp64_compat', ...
    'scaled', 'fp64_scaled', 'dd', 'double_double', ...
    'qd', 'quad_double');
if isfield(aliases, mode), mode = aliases.(mode); end
end
