function [field, info] = green_surface_transfer(source, target, phys, options)
% Public precision boundary; physical kernels and backend selection follow below.
if nargin<1 || isempty(source), source=struct(); end
if nargin<2 || isempty(target), target=struct(); end
if nargin<3 || isempty(phys), phys=struct(); end
if nargin<4 || isempty(options), options=struct(); end
if isfield(options,'algorithm') && strcmp(options.algorithm,'axial_csp_contour')
    [field,info]=drd_green.core.axial_csp_contour(source,target,phys,options);
    return;
end
if isfield(options,'operation') && strcmp(options.operation,'mode_spectrum')
    options.algorithm='modal_ring';
    options.calculate_electric=false;options.calculate_magnetic=false;options.calculate_current=false;
    target=struct('xyz_m',[0 0 0],'normal_xyz',[0 0 1],'dS_m2',1,'ring_id',1);
    if isfield(options,'m_values'),options.m_values=unique(options.m_values(:).','stable');end
end
requested='fp64_compat';if isfield(options,'precision'),requested=options.precision;end
requested=drd_green.core.precision_io('mode',requested);
options.precision=requested;compute=requested;
conversion_started=tic;
[args,input_conversion]=drd_green.core.precision_io('inputs',compute,{source,target,phys,options},options);
source=args{1};
target=args{2};
phys=args{3};
options=args{4};
modal=strcmp(option_text(options,'algorithm','direct'),'modal_ring') && ...
    ~strcmp(option_text(options,'operation','field'),'mode_spectrum');
if modal
    assert(isfield(source,'ring_id')&&isnumeric(source.ring_id)&&isreal(source.ring_id), ...
        'Green:RingCounts','The modal source needs numeric ring IDs.');
    ids=double(source.ring_id(:));
    assert(all(ids>=1 & ids<=numel(ids) & ids==fix(ids)), ...
        'Green:RingCounts','Use consecutive ring IDs starting at 1.');
    counts=accumarray(ids,1);
    original=options;
    options=drd_green.core.spectrum(options,counts);
end
if isfield(options,'reuse_operator')&&options.reuse_operator
    b=option_text(options,'backend','mcode_serial');
    native=strcmp(b,'native_cpu')&&~strcmp(option_text(options,'kernel_variant','auto'),'reference');
    assert(modal&&(native||(strcmp(compute,'fp64_compat')&&strcmp(b,'mcode_serial')))&& ...
        ~isfield(options,'backend_function')&&~isfield(options,'pairwise_backend_function'), ...
        'Green:OperatorBackend','Use modal_ring with indexed native CPU or FP64 Compat M-code for operator reuse.');
    if native,options.kernel_variant='accelerated';end
end
input_conversion.elapsed_seconds=toc(conversion_started);
[field,info]=evaluate(source,target,phys,options);
if modal && isfield(info,'backend_info') && isfield(info.backend_info,'selected_m')
    [~,info.spectrum]=drd_green.core.spectrum(original,counts,info.backend_info.selected_m);
    if isfield(info.backend_info,'operator'),info.operator=info.backend_info.operator;end
    if nargout<2 && ~isempty(info.spectrum.warning)
        warning('Green:RestrictedSpectrum','%s',info.spectrum.warning);
    end
end
input_conversion.requested_precision=requested;
info.precision_io=input_conversion;
info.compute_precision=compute;
info.output_precision=compute;
end

function [field, info] = evaluate(source, target, phys, options)
%GREEN_SURFACE_TRANSFER Public precision-dispatching solver entry point.
if nargin < 1, source = struct(); end
if nargin < 2, target = struct(); end
if nargin < 3, phys = struct(); end
if nargin < 4 || isempty(options), options = struct(); end
precision = precision_mode(options);
% Higher-precision outputs are part of the public transport contract.
if ~strcmp(precision, 'fp64_compat')
    options.return_precision_components = true;
    options.return_scaled_output = true;
end
custom_backend=isfield(options,'backend_function') && ~isempty(options.backend_function);
options = configure_backend(options, precision);
if strcmp(option_text(options,'operation','field'),'mode_spectrum') && ...
        strcmp(precision,'fp64_compat') && strcmp(options.backend,'mcode_serial')
    [~,~,detail]=drd_green.core.green_modal_ring.solve(source,target,phys,options);
    field=struct();info=struct('operation','mode_spectrum','backend','mcode_serial', ...
        'precision',precision,'mode_spectrum',detail.mode_spectrum);return;
end
if strcmp(precision,'fp64_compat') && ~custom_backend && ...
        strcmp(option_text(options,'algorithm','direct'),'modal_ring') && ...
        any(strcmp(options.backend,{'native_cpu','cuda'}))
    [field,info]=drd_green.core.green_modal_compiled(source,target,phys,options,precision);
    return;
end
if ~strcmp(precision,'fp64_compat') && ~custom_backend
    [source,target,phys,options]=drd_green.core.green_prepare_parameters(source,target,phys,options);
    drd_green.core.green_validate_selected_inputs(source,target,phys,options,precision);
    if strcmp(options.backend,'mcode_serial')
        [field,info]=drd_green.core.green_precision_mcode_core(source,target,phys,options,precision);
    else
        [field,info]=drd_green.core.green_modal_compiled(source,target,phys,options,precision);
    end
    return;
end
drd_green.core.green_validate_selected_inputs(source,target,phys,options,precision);
source = drd_green.core.green_prepare_current_transport(source, precision);
switch precision
    case 'fp64_compat'
        [field, info] = drd_green.backends.mcode.fp64_compat.green_surface_transfer_fp64_compat( ...
            source, target, phys, options);
    case 'fp64_scaled'
        [field, info] = drd_green.backends.mcode.fp64_scaled.green_surface_transfer_fp64_scaled( ...
            source, target, phys, options);
    case 'double_double'
        [field, info] = drd_green.backends.mcode.double_double.green_surface_transfer_double_double( ...
            source, target, phys, options);
    case 'quad_double'
        [field, info] = drd_green.backends.mcode.quad_double.green_surface_transfer_quad_double( ...
            source, target, phys, options);
    case 'mpfr'
        [field, info] = drd_green.backends.native_cpu.mpfr.green_surface_transfer_mpfr( ...
            source, target, phys, options);
    otherwise
        error('green_surface_transfer:PrecisionUnavailable', ...
            ['Precision %s is not installed for ', ...
             'green_surface_transfer.'], precision);
end

function options = configure_backend(options, precision)
if isfield(options, 'backend_function') && ~isempty(options.backend_function)
    return;
end
backend = option_text(options, 'backend', 'serial_mcode');
algorithm = option_text(options, 'algorithm', 'direct');
root = fileparts(mfilename('fullpath'));
if ~any(strcmp(algorithm, {'direct', 'modal_ring'}))
    return;
end
serial_backends = {'serial_mcode', 'mcode_serial', 'mcode', 'serial'};
native_backends = {'native_cpu', 'native_cpu_serial', ...
    'native_cpu_parallel', 'openmp'};
cuda_backends = {'cuda', 'cuda_fp64', 'cuda_mixed'};
if strcmp(precision, 'fp64_scaled')
    if any(strcmp(backend, serial_backends))
        options.backend = 'mcode_serial';
        return;
    end
    if any(strcmp(backend, native_backends))

        options.backend = 'native_cpu';
        options.backend_function = ...
            @drd_green.backends.native_cpu.fp64_scaled.green_surface_transfer_fp64_scaled_native;
        return;
    end
    if any(strcmp(backend, cuda_backends))

        options.backend = 'cuda';
        options.backend_function = ...
            @drd_green.backends.cuda.fp64_scaled.green_surface_transfer_cuda_fp64_scaled;
        return;
    end
    error('green_surface_transfer:BackendUnavailable', ...
        'Backend %s is not implemented for fp64_scaled %s transfer.', ...
        backend, algorithm);
end
if strcmp(precision, 'mpfr')
    if isfield(options, 'backend') && ~isempty(options.backend) && ...
            ~any(strcmp(backend, native_backends))
        error('green_surface_transfer:BackendUnavailable', ...
            'MPFR is available only with backend native_cpu.');
    end

    options.backend = 'native_cpu';
    options.backend_function = @drd_green.backends.native_cpu.mpfr.green_surface_transfer_mpfr_native;
    return;
end
if any(strcmp(precision, {'double_double', 'quad_double'}))
    if any(strcmp(backend, serial_backends))
        options.backend = 'mcode_serial';
        return;
    end
    if any(strcmp(backend, native_backends))

        options.backend = 'native_cpu';
        options.backend_function = @drd_green.backends.native_cpu.quad_double.green_surface_transfer_qd_native;
        return;
    end
    if any(strcmp(backend, cuda_backends))

        options.backend = 'cuda';
        if strcmp(precision, 'double_double')
            options.backend_function = ...
                @drd_green.backends.cuda.double_double.green_surface_transfer_cuda_double_double;
        else
            options.backend_function = ...
                @drd_green.backends.cuda.quad_double.green_surface_transfer_cuda_quad_double;
        end
        return;
    end
    error('green_surface_transfer:BackendUnavailable', ...
        'Backend %s is not implemented for %s %s transfer.', ...
        backend, precision, algorithm);
end
if ~strcmp(precision, 'fp64_compat')
    error('green_surface_transfer:PrecisionUnavailable', ...
        'Precision %s is not installed.', precision);
end
if any(strcmp(backend, serial_backends))
    options.backend = 'mcode_serial';
    return;
end
if any(strcmp(backend, native_backends))

    options.backend = 'native_cpu';
    options.backend_function = @drd_green.backends.native_cpu.fp64_compat.shared_native_cpu.green_surface_transfer_native_cpu;
    return;
end
if any(strcmp(backend, cuda_backends))

    options.backend = 'cuda';
    options.backend_function = @drd_green.backends.cuda.fp64_compat.po_cuda.green_surface_transfer_cuda;
    return;
end
if any(strcmp(backend, {'octave_ocl', 'ocl'}))

    options.backend = 'octave_ocl';
    options.backend_function = @drd_green.backends.octave_ocl.fp64_compat.po_ocl.green_surface_transfer_ocl;
    return;
end
error('green_surface_transfer:BackendUnavailable', ...
    'Backend %s is not implemented for fp64_compat %s transfer.', ...
    backend, algorithm);
end
end

function value = option_text(options, name, fallback)
value = fallback;
if isfield(options, name) && ~isempty(options.(name))
    value = lower(strtrim(char(options.(name))));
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
