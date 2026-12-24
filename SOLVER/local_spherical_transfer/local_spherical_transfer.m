function [field, local_model, info] = local_spherical_transfer(source, target, phys, options)
% Public precision boundary; physical kernels and backend selection follow below.
if nargin<1 || isempty(source), source=struct(); end
if nargin<2 || isempty(target), target=struct(); end
if nargin<3 || isempty(phys), phys=struct(); end
if nargin<4 || isempty(options), options=struct(); end
requested='fp64_compat';if isfield(options,'precision'),requested=options.precision;end
requested=drd_local.core.precision_io('mode',requested);
options.precision=requested;compute=requested;
conversion_started=tic;
[args,input_conversion]=drd_local.core.precision_io('inputs',compute,{source,target,phys,options},options);
source=args{1};
target=args{2};
phys=args{3};
options=args{4};
input_conversion.elapsed_seconds=toc(conversion_started);
ex=options.expansion; N=ex.order_N;
assert(isnumeric(N)&&isreal(N)&&isscalar(N)&&isfinite(N)&&N>=1&&fix(N)==N,'Invalid local order N.');
explicit=isfield(ex,'m_values')&&~isempty(ex.m_values);
policy='all';if explicit,policy='manual';end
if isfield(options,'mode_policy'),policy=options.mode_policy;end
available=-N:N;
switch policy
    case 'all'
        assert(~explicit||isequal(sort(ex.m_values(:).'),available),'Full local spectrum conflicts with a reduced m list.');
        options.expansion.m_values=available;
    case 'manual'
        assert(explicit&&isnumeric(ex.m_values)&&isreal(ex.m_values)&&isvector(ex.m_values)&& ...
            all(ismember(ex.m_values(:),available)),'Specify signed local modes within [-N,N].');
        options.expansion.m_values=unique(ex.m_values(:).','stable');
    otherwise,error('Local:ModePolicy','Choose all or manual for local SWE.');
end
[field,local_model,info]=evaluate(source,target,phys,options);
selected=local_model.input_m_values(:).';
assert(isequal(sort(selected),sort(options.expansion.m_values)),'Local backend returned a different mode set.');
omitted=setdiff(available,selected);
info.spectrum=struct('policy',policy,'available_m',available,'selected_m',selected, ...
    'omitted_m',omitted,'available_count',numel(available),'selected_count',numel(selected), ...
    'restricted',~isempty(omitted),'convergence_verified',false,'warning','');
if ~isempty(omitted)
    info.spectrum.warning=sprintf('Restricted local SWE: %d of %d modes. Not a full-field reconstruction.',numel(selected),numel(available));
    if nargout<3,warning('Local:RestrictedSpectrum','%s',info.spectrum.warning);end
end
input_conversion.requested_precision=requested;
info.precision_io=input_conversion;
info.compute_precision=compute;
info.output_precision=compute;
end

function [field, local_model, info] = evaluate(source, target, phys, options)
%LOCAL_SPHERICAL_TRANSFER Public precision-dispatching solver entry point.
if nargin < 1, source = struct(); end
if nargin < 2, target = struct(); end
if nargin < 3, phys = struct(); end
if nargin < 4 || isempty(options), options = struct(); end
precision = precision_mode(options);
options.precision = precision;
options = configure_backend(options, precision);
if ~strcmp(precision,'fp64_compat')
    [source, target, phys, prepared_expansion, options] = drd_local.core.local_current_transport( ...
        'prepare', source, target, phys, options.expansion, options);
    options.expansion = prepared_expansion;
end
switch precision
    case 'fp64_compat'
        [field, local_model, info] = ...
            drd_local.backends.mcode.fp64_compat.local_spherical_transfer_fp64_compat( ...
            source, target, phys, options);
    case 'fp64_scaled'
        [field, local_model, info] = ...
            drd_local.backends.mcode.fp64_scaled.local_spherical_transfer_fp64_scaled( ...
            source, target, phys, options);
    case 'double_double'
        [field, local_model, info] = ...
            drd_local.backends.mcode.double_double.local_spherical_transfer_double_double( ...
            source, target, phys, options);
    case 'quad_double'
        [field, local_model, info] = ...
            drd_local.backends.mcode.quad_double.local_spherical_transfer_quad_double( ...
            source, target, phys, options);
    case 'mpfr'
        [field, local_model, info] = ...
            drd_local.backends.native_cpu.mpfr.local_spherical_transfer_mpfr( ...
            source, target, phys, options);
    otherwise
        error('local_spherical_transfer:PrecisionUnavailable', ...
            ['Precision %s is not installed for ', ...
             'local_spherical_transfer.'], precision);
end

if ~strcmp(precision,'fp64_compat')
    field.xyz_precision_components = options.current_transport_metadata.target_xyz_m;
    local_model.center_precision_components = options.current_transport_metadata.center_xyz_m;
    info.geometry_accelerated=~isempty(options.transport_geometry);
    if info.geometry_accelerated
        geometry_exponent=options.transport_geometry.shift;
    else
        [~,geometry_exponent]=drd_local.core.local_current_transport('geometry',options.current_transport,false,true);
    end
    if geometry_exponent~=0
        for name={'source_radius_min_m','source_radius_max_m','target_radius_max_m'}
            local_model.(name{1})=pow2(local_model.(name{1}),geometry_exponent);
        end
    end
    if options.current_transport(5)>0, local_model.input_time_convention='exp(-iwt)'; end
end

function options = configure_backend(options, precision)
root = fileparts(mfilename('fullpath'));
backend = option_text(options, 'backend', 'serial_mcode');
if strcmp(precision, 'fp64_scaled')
    if isfield(options, 'backend_function') && ...
            ~isempty(options.backend_function)
        return;
    end
    if any(strcmp(backend, ...
            {'serial_mcode', 'mcode_serial', 'mcode', 'serial'}))
        options.backend = 'mcode_serial';
        return;
    end
    if any(strcmp(backend, ...
            {'native_cpu', 'native_cpu_parallel', 'openmp'}))

        options.backend = 'native_cpu';
        options.backend_function = @drd_local.backends.native_cpu.fp64_scaled.local_spherical_fp64_scaled_native;
        return;
    end
    if any(strcmp(backend, {'cuda', 'hybrid_cpu_cuda'}))

        options.backend = 'cuda';
        options.backend_function = @drd_local.backends.cuda.fp64_scaled.local_spherical_cuda_fp64_scaled;
        return;
    end
    error('local_spherical_transfer:BackendUnavailable', ...
        'Backend %s is not implemented for fp64_scaled.', backend);
elseif any(strcmp(precision, {'double_double', 'quad_double'}))
    if any(strcmp(backend, ...
            {'serial_mcode', 'mcode_serial', 'mcode', 'serial'}))
        options.backend = 'mcode_serial';
        return;
    end
    if any(strcmp(backend, ...
            {'native_cpu', 'native_cpu_parallel', 'openmp'}))

        options.backend = 'native_cpu';
        options.backend_function = @drd_local.backends.native_cpu.quad_double.local_spherical_qd_native;
        return;
    end
    if any(strcmp(backend, {'cuda', 'hybrid_cpu_cuda'}))

        options.backend = 'cuda';
        if strcmp(precision, 'double_double')
            options.backend_function = @drd_local.backends.cuda.double_double.local_spherical_cuda_double_double;
        else
            options.backend_function = @drd_local.backends.cuda.quad_double.local_spherical_cuda_quad_double;
        end
        return;
    end
    error('local_spherical_transfer:BackendUnavailable', ...
        'Backend %s is not implemented for %s.', backend, precision);
elseif strcmp(precision, 'mpfr')
    if ~any(strcmp(backend, ...
            {'native_cpu', 'native_cpu_parallel', 'openmp'}))
        error('local_spherical_transfer:BackendUnavailable', ...
            'MPFR is available only with backend native_cpu.');
    end

    options.backend = 'native_cpu';
    options.backend_function = @drd_local.backends.native_cpu.mpfr.local_spherical_mpfr_native;
    return;
end
if ~strcmp(precision, 'fp64_compat') || ...
        (isfield(options, 'backend_function') && ...
         ~isempty(options.backend_function))
    return;
end
switch backend
    case {'serial_mcode', 'mcode_serial', 'mcode', 'serial'}
        options.backend = 'mcode_serial';
        return;
    case {'cuda', 'hybrid_cpu_cuda'}
        branch = 'cuda';
    case {'native_cpu', 'native_cpu_parallel', 'openmp'}
        branch = 'native_cpu';
    otherwise
        error('local_spherical_transfer:BackendUnavailable', ...
            'Backend %s is not implemented for fp64_compat.', backend);
end

options.backend_function = str2func(['drd_local.backends.' branch ...
    '.fp64_compat.local_spherical_native.local_spherical_transfer_native']);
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
