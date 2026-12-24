function [result, info] = bor_mom_closed_pec(source, target, phys, options)
% Public precision boundary; physical kernels and backend selection follow below.
if nargin<1 || isempty(source), source=struct(); end
if nargin<2 || isempty(target), target=struct(); end
if nargin<3 || isempty(phys), phys=struct(); end
if nargin<4 || isempty(options), options=struct(); end
requested='fp64_compat';if isfield(options,'precision'),requested=options.precision;end
requested=drd_bor_closed.core.precision_io('mode',requested);
options.precision=requested;compute=requested;
[source,illumination_info]=drd_bor_closed.illumination(source,phys,options);
if ~strcmp(requested,'fp64_compat'),options.return_precision_components=true;end
compute='fp64_compat'; % Geometry, assembly and postprocessing retain the documented BOR scope.
conversion_started=tic;
[args,input_conversion]=drd_bor_closed.core.precision_io('inputs',compute,{source,target,phys,options},options);
source=args{1};
target=args{2};
phys=args{3};
options=args{4};
input_conversion.elapsed_seconds=toc(conversion_started);
[result,info]=evaluate(source,target,phys,options);
input_conversion.requested_precision=requested;
info.precision_io=input_conversion;
info.compute_precision=compute;
info.output_precision=compute;
info.precision_io.scope='FP64 assembly and reconstruction; selected precision in modal solve only';
info.modal_solve_precision=requested;
info.illumination=illumination_info;
end

function [result, info] = evaluate(source, target, phys, options)
%BOR_MOM_CLOSED_PEC Public precision-dispatching solver entry point.
if nargin < 1, source = struct(); end
if nargin < 2, target = struct(); end
if nargin < 3, phys = struct(); end
if nargin < 4 || isempty(options), options = struct(); end
precision = precision_mode(options);
options = configure_backend(options, precision);
switch precision
    case 'fp64_compat'
        [result, info] = drd_bor_closed.backends.mcode.fp64_compat.bor_mom_closed_pec_fp64_compat( ...
            source, target, phys, options);
    case 'fp64_scaled'
        [result, info] = drd_bor_closed.backends.mcode.fp64_scaled.bor_mom_closed_pec_fp64_scaled( ...
            source, target, phys, options);
    case 'double_double'
        [result, info] = drd_bor_closed.backends.mcode.double_double.bor_mom_closed_pec_double_double( ...
            source, target, phys, options);
    case 'quad_double'
        [result, info] = drd_bor_closed.backends.mcode.quad_double.bor_mom_closed_pec_quad_double( ...
            source, target, phys, options);
    case 'mpfr'
        [result, info] = drd_bor_closed.backends.native_cpu.mpfr.bor_mom_closed_pec_mpfr( ...
            source, target, phys, options);
    otherwise
        error('bor_mom_closed_pec:PrecisionUnavailable', ...
            'Precision %s is not installed for bor_mom_closed_pec.', precision);
end

function options = configure_backend(options, precision)
if strcmp(precision, 'fp64_compat') && ...
        isfield(options, 'backend_function') && ~isempty(options.backend_function)
    return;
end
backend = option_text(options, 'backend', '');
execution = option_text(options, 'execution_backend', '');
if strcmp(backend,'native_modal')
    % Historical API selected this implementation separately from hardware.
    if isempty(execution),execution='single_cpu';end
    switch execution
        case 'single_cpu',backend='native_cpu_serial';
        case 'parallel_cpu',backend='native_cpu';
        case 'cuda',backend='cuda';
        otherwise
            error('bor_mom_closed_pec:Backend','Unknown execution_backend %s.',execution);
    end
end
if isempty(backend)
    if ~isempty(execution)
        backend = execution;
    elseif any(strcmp(precision, {'double_double','quad_double','mpfr'}))
        backend = 'native_cpu';
    else
        backend = 'mcode_serial';
    end
end
switch backend
    case {'mcode_serial','serial_mcode','mcode','single_cpu'}
        backend = 'mcode_serial'; expected = 'single_cpu';
    case {'native_cpu','native_cpu_openmp','native','parallel_cpu'}
        backend = 'native_cpu'; expected = 'parallel_cpu';
    case {'native_cpu_serial','native_serial'}
        backend = 'native_cpu_serial'; expected = 'single_cpu';
    case {'cuda','native_cuda'}
        backend = 'cuda'; expected = 'cuda';
    otherwise
        error('bor_mom_closed_pec:Backend','Unknown backend %s.',backend);
end
if ~isempty(execution) && ~strcmp(execution,expected)
    error('bor_mom_closed_pec:BackendConflict', ...
        'backend and execution_backend select different execution paths.');
end
options.backend = backend;
options.execution_backend = expected;
if ~strcmp(precision,'fp64_compat')
    if strcmp(precision,'fp64_scaled')
        allowed = strcmp(backend,'mcode_serial');
    else
        allowed = strcmp(backend,'native_cpu');
    end
    if ~allowed
        error('bor_mom_closed_pec:BackendUnavailable', ...
            ['BOR %s does not support backend %s. Scaled uses M-code; ', ...
             'DD/QD/MPFR refine only the modal linear solve on Native CPU.'], ...
            precision,backend);
    end
    return;
end
if strcmp(backend,'mcode_serial'), return; end
root = fileparts(mfilename('fullpath'));
if strcmp(backend, 'cuda')
    branch = 'cuda';
else
    branch = 'native_cpu';
end

options.backend_function = str2func(['drd_bor_closed.backends.' branch ...
    '.fp64_compat.bor_mom_modal_native.bor_mom_modal_native_backend']);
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
    'scaled', 'fp64_scaled', 'dd', 'double_double', ...
    'qd', 'quad_double');
if isfield(aliases, mode), mode = aliases.(mode); end
end
