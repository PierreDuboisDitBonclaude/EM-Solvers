function [swe_model, info] = swe_from_currents(source, expansion, phys, options)
% Public precision boundary; physical kernels and backend selection follow below.
if nargin<1 || isempty(source), source=struct(); end
if nargin<2 || isempty(expansion), expansion=struct(); end
if nargin<3 || isempty(phys), phys=struct(); end
if nargin<4 || isempty(options), options=struct(); end
requested='fp64_compat';if isfield(options,'precision'),requested=options.precision;end
requested=drd_swe_current.core.precision_io('mode',requested);
options.precision=requested;compute=requested;
conversion_started=tic;
[args,input_conversion]=drd_swe_current.core.precision_io('inputs',compute,{source,expansion,phys,options},options);
source=args{1};
expansion=args{2};
phys=args{3};
options=args{4};
input_conversion.elapsed_seconds=toc(conversion_started);
policy='all';if isfield(options,'mode_policy'),policy=options.mode_policy;end
if isfield(expansion,'max_abs_m')&&~isempty(expansion.max_abs_m)
    assert(~strcmp(policy,'adaptive'),'An adaptive SWE cannot also have a manual mode limit.');
    policy='manual';options.mode_policy='all';
elseif strcmp(policy,'manual')
    error('SWE:ModePolicy','Manual SWE needs expansion.max_abs_m.');
end
[swe_model,info]=evaluate(source,expansion,phys,options);
available=-expansion.order_N:expansion.order_N;
selected=swe_model.m_values(:).'; omitted=setdiff(available,selected);
info.spectrum=struct('policy',policy,'available_m',available,'selected_m',selected, ...
    'omitted_m',omitted,'available_count',numel(available),'selected_count',numel(selected), ...
    'restricted',~isempty(omitted),'convergence_verified',false,'warning','');
% With strict sampling disabled, a mode can be resolved on some rings only.
limit=floor((info.phi_point_count_min-1)/2);
partial=selected(abs(selected)>limit);
info.spectrum.all_rings_max_abs_m=min(expansion.order_N,limit);
info.spectrum.partial_ring_m=partial;
if ~isempty(omitted)
    info.spectrum.warning=sprintf('Restricted SWE: %d of %d modes at N=%d. Check selection and Phi sampling.',numel(selected),numel(available),expansion.order_N);
end
if ~isempty(partial)
    info.spectrum.warning=strtrim(sprintf(['%s Partial ring coverage: %d selected modes with |m| > %d ' ...
        'use only rings with more than 2|m| samples. Check azimuthal convergence.'], ...
        info.spectrum.warning,numel(partial),limit));
end
if nargout<2 && ~isempty(info.spectrum.warning)
    warning('SWE:RestrictedSpectrum','%s',info.spectrum.warning);
end
input_conversion.requested_precision=requested;
info.precision_io=input_conversion;
info.compute_precision=compute;
info.output_precision=compute;
end

function [swe_model, info] = evaluate(source, expansion, phys, options)
%SWE_FROM_CURRENTS Public precision-dispatching solver entry point.
if nargin < 1, source = struct(); end
if nargin < 2, expansion = struct(); end
if nargin < 3, phys = struct(); end
if nargin < 4 || isempty(options), options = struct(); end
started=tic;
precision = precision_mode(options);
options.precision = precision;
options = configure_backend(options, precision);
if ~strcmp(precision,'fp64_compat')
    [source, unused_target, phys, expansion, options] = drd_swe_current.core.swe_current_transport( ...
        'prepare', source, struct('xyz_m',zeros(0,3)), phys, expansion, options);
end
switch precision
    case 'fp64_compat'
        [swe_model, info] = drd_swe_current.backends.mcode.fp64_compat.swe_from_currents_fp64_compat( ...
            source, expansion, phys, options);
    case 'fp64_scaled'
        [swe_model, info] = drd_swe_current.backends.mcode.fp64_scaled.swe_from_currents_fp64_scaled( ...
            source, expansion, phys, options);
    case 'double_double'
        [swe_model, info] = drd_swe_current.backends.mcode.double_double.swe_from_currents_double_double( ...
            source, expansion, phys, options);
    case 'quad_double'
        [swe_model, info] = drd_swe_current.backends.mcode.quad_double.swe_from_currents_quad_double( ...
            source, expansion, phys, options);
    case 'mpfr'
        [swe_model, info] = drd_swe_current.backends.native_cpu.mpfr.swe_from_currents_mpfr( ...
            source, expansion, phys, options);
    otherwise
        error('swe_from_currents:PrecisionUnavailable', ...
            'Precision %s is not installed for swe_from_currents.', precision);
end

if ~strcmp(precision,'fp64_compat')
    swe_model.frame_precision = rmfield(options.current_transport_metadata,{'phys','target_xyz_m'});
    swe_model.plan.phys_precision = options.current_transport_metadata.phys;
    swe_model.minimum_sphere_radius_precision_components = options.current_transport_minimum_sphere;
end
info.elapsed_seconds=toc(started);

function options = configure_backend(options, precision)
root = fileparts(mfilename('fullpath'));
backend = option_text(options, 'backend', 'serial_mcode');
if isfield(options, 'coefficient_backend_function') && ...
        ~isempty(options.coefficient_backend_function)
    return;
end
serial_backends = {'serial_mcode', 'mcode_serial', 'mcode', 'serial'};
native_backends = {'native_cpu', 'native_cpu_serial', ...
    'native_cpu_parallel', 'openmp'};
cuda_backends = {'cuda', 'cuda_fp64', 'cuda_mixed'};

if any(strcmp(precision,{'fp64_scaled','double_double','quad_double'}))
    variant=option_text(options,'precision_kernel_variant','ring_blocked');
    preparation=option_text(options,'precision_preparation','backend');
    if ~any(strcmp(variant,{'ring_blocked','mode_serial'}))
        error('swe_from_currents:KernelVariant','precision_kernel_variant must be ring_blocked or mode_serial.');
    end
    if ~any(strcmp(preparation,{'backend','mcode'}))
        error('swe_from_currents:Preparation','precision_preparation must be backend or mcode.');
    end
    options.precision_kernel_variant=variant;options.precision_preparation=preparation;
end

if strcmp(precision, 'mpfr')
    if isfield(options, 'backend') && ~isempty(options.backend) && ...
            ~any(strcmp(backend, native_backends))
        error('swe_from_currents:BackendUnavailable', ...
            'MPFR is available only with backend native_cpu.');
    end

    options.backend = 'native_cpu';
    options.coefficient_backend_function = ...
        @drd_swe_current.backends.native_cpu.mpfr.swe_from_currents_mpfr_native_projector;
    return;
end

if ~strcmp(precision, 'fp64_compat')
    if any(strcmp(backend, serial_backends))
        options.backend = 'serial_mcode';
        options.coefficient_backend_function = ...
            @drd_swe_current.core.swe_from_currents_expansion_core;
        return;
    end
    if any(strcmp(backend, native_backends))
        if strcmp(backend,'native_cpu_serial'),options.threads=1;end
        options.backend = 'native_cpu';

        if strcmp(option_text(options,'precision_kernel_variant','ring_blocked'),'ring_blocked')
            options.coefficient_backend_function = @(N,p,s,m,o) ...
                drd_swe_current.core.swe_current_acceleration('project',N,p,s,m,o);
            return;
        end

        if strcmp(precision, 'fp64_scaled')
            options.coefficient_backend_function = ...
                @drd_swe_current.backends.native_cpu.fp64_scaled.swe_from_currents_fp64_scaled_native_projector;
        elseif any(strcmp(precision, {'double_double', 'quad_double'}))
            options.coefficient_backend_function = ...
                @drd_swe_current.backends.native_cpu.quad_double.swe_from_currents_qd_native_projector;
        else
            error('swe_from_currents:BackendUnavailable', ...
                'Backend native_cpu is not implemented for %s.', precision);
        end
        return;
    end
    if any(strcmp(backend, cuda_backends))
        options.backend = 'cuda';

        if strcmp(option_text(options,'precision_kernel_variant','ring_blocked'),'ring_blocked')
            options.coefficient_backend_function = @(N,p,s,m,o) ...
                drd_swe_current.core.swe_current_acceleration('project',N,p,s,m,o);
            return;
        end

        if strcmp(precision, 'fp64_scaled')
            options.coefficient_backend_function = ...
                @drd_swe_current.backends.cuda.fp64_scaled.swe_from_currents_cuda_fp64_scaled;
        elseif strcmp(precision, 'double_double')
            options.coefficient_backend_function = ...
                @drd_swe_current.backends.cuda.double_double.swe_from_currents_cuda_double_double;
        elseif strcmp(precision, 'quad_double')
            options.coefficient_backend_function = ...
                @drd_swe_current.backends.cuda.quad_double.swe_from_currents_cuda_quad_double;
        else
            error('swe_from_currents:BackendUnavailable', ...
                'Backend CUDA is not implemented for %s.', precision);
        end
        return;
    end
    error('swe_from_currents:BackendUnavailable', ...
        'Backend %s is not implemented for %s.', backend, precision);
end

if ~any(strcmp(backend, [serial_backends, native_backends, cuda_backends]))
    error('swe_from_currents:BackendUnavailable', ...
        'Backend %s is not implemented for fp64_compat.', backend);
end
radial_backend = option_text(options, 'swe_radial_backend', backend);
projector_backend = option_text(options, 'swe_projector_backend', backend);
needs_radial = ~any(strcmp(radial_backend, ...
    {'serial_mcode', 'mcode_serial', 'mcode', 'serial'}));
needs_projector = ~any(strcmp(projector_backend, ...
    {'serial_mcode', 'mcode_serial', 'mcode', 'serial'}));
if ~needs_radial && ~needs_projector
    options.backend = 'serial_mcode';
    return;
end
branch = 'native_cpu';
if any(strcmp(projector_backend, [cuda_backends, {'hybrid_cpu_cuda'}])) || ...
        any(strcmp(radial_backend, [cuda_backends, {'hybrid_cpu_cuda'}]))
    branch = 'cuda';
end
options.backend = branch;

if needs_radial && (~isfield(options, 'radial_function') || ...
        isempty(options.radial_function))
    options.radial_function = str2func(['drd_swe_current.backends.' branch ...
        '.fp64_compat.swe_native.swe_from_currents_native_radial']);
end
if needs_projector && (~isfield(options, 'projector_function') || ...
        isempty(options.projector_function))
    options.projector_function = str2func(['drd_swe_current.backends.' branch ...
        '.fp64_compat.swe_native.swe_from_currents_native_projector']);
end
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
