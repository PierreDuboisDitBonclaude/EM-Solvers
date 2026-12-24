function [field, info] = farfield_from_currents(source, target, phys, options)
% Public precision boundary; physical kernels and backend selection follow below.
if nargin<1 || isempty(source), source=struct(); end
if nargin<2 || isempty(target), target=struct(); end
if nargin<3 || isempty(phys), phys=struct(); end
if nargin<4 || isempty(options), options=struct(); end
requested='fp64_compat';if isfield(options,'precision'),requested=options.precision;end
requested=drd_farfield.core.precision_io('mode',requested);
options.precision=requested;compute=requested;
algorithm='direct';if isfield(options,'algorithm'),algorithm=lower(char(options.algorithm));end
% The analytical integral is opt-in. Never replace a requested direct sum
% or NUFFT with a projection onto two modes.
check=isfield(options,'operation')&&strcmp(options.operation,'symmetry_check');
if check||strcmp(algorithm,'rotational_bessel')
    assert(~isempty(which('farfield_rotational_bessel')),'Farfield:Path', ...
        'Add the sibling farfield_rotational_bessel solver folder to the path.');
    options.algorithm='rotational_bessel';
    if ~isfield(options,'output'),options.output='at_radius';end
    [field,info]=farfield_rotational_bessel(source,target,phys,options);
    return;
end
backend='';if isfield(options,'backend'),backend=lower(char(options.backend));end
is_nufft=any(strcmp(algorithm,{'nufft','nufft_type3','type3_nufft'}))||any(strcmp(backend,{'nufft','nufft_cpu','nufft_gpu'}));
if is_nufft
    input_state=drd_farfield.core.precision_io('scan',{source,target,phys});
    if isfield(options,'round_to_fp64')
        flag=options.round_to_fp64;
        if ~(islogical(flag)||isnumeric(flag))||~isreal(flag)||~isscalar(flag)||~any(flag==[0 1])
            error('farfield_from_currents:RoundingPolicy','round_to_fp64 must be true or false.');
        end
    end
    if isfield(options,'round_to_fp64') && options.round_to_fp64==0 && (input_state.has_payload||~strcmp(requested,'fp64_compat'))
        error('farfield_from_currents:RoundingProhibited','NUFFT requires FP64 conversion, explicitly prohibited by the caller.');
    end
    if ~isfield(options,'round_to_fp64'),options.round_to_fp64=true;end
    compute='fp64_compat';options.precision=compute;
end
conversion_started=tic;
[args,input_conversion]=drd_farfield.core.precision_io('inputs',compute,{source,target,phys,options},options);
source=args{1};
target=args{2};
phys=args{3};
options=args{4};
if is_nufft,options=configure_nufft_target(target,options);end
input_conversion.elapsed_seconds=toc(conversion_started);
[field,info]=evaluate(source,target,phys,options);
input_conversion.requested_precision=requested;
info.precision_io=input_conversion;
info.compute_precision=compute;
info.output_precision=compute;
end

function options=configure_nufft_target(target,options)
rotate=isfield(options,'nufft_rotate_cut_groups')&&logical(options.nufft_rotate_cut_groups);
if ~rotate,return;end
if isfield(target,'direction_layout')&&~strcmpi(char(target.direction_layout),'phi_cuts')
    options.nufft_rotate_cut_groups=false;
    return;
end
if isfield(target,'cut_group_id')&&~isempty(target.cut_group_id)
    groups=target.cut_group_id;
elseif isfield(options,'nufft_cut_group_id')&&~isempty(options.nufft_cut_group_id)
    % Preserve the original public API for callers that provide groups explicitly.
    groups=options.nufft_cut_group_id;
else
    options.nufft_rotate_cut_groups=false;
    return;
end
if ~isnumeric(groups)||~isvector(groups)||~isfield(target,'direction_xyz')|| ...
        numel(groups)~=size(target.direction_xyz,1)||any(~isfinite(groups(:)))
    error('farfield_from_currents:CutGroups','Cut groups must assign every far-field direction.');
end
rotation=eye(3);
if isfield(target,'cut_frame_rotation_local_to_global')&& ...
        ~isempty(target.cut_frame_rotation_local_to_global)
    rotation=double(target.cut_frame_rotation_local_to_global);
end
if ~isequal(size(rotation),[3 3])||any(~isfinite(rotation(:)))|| ...
        norm(rotation.'*rotation-eye(3),'fro')>1e-10||det(rotation)<=0
    error('farfield_from_currents:CutFrame','The FarCut frame must be a proper orthonormal rotation.');
end
options.nufft_cut_group_id=double(groups(:));
options.nufft_cut_frame_rotation_local_to_global=rotation;
end

function [field, info] = evaluate(source, target, phys, options)
%FARFIELD_FROM_CURRENTS Public precision-dispatching solver entry point.
% OPTIONS.round_to_fp64=true explicitly permits precise inputs for NUFFT.
% NUFFT still computes FP64; input conversion is recorded in INFO.
if nargin < 1, source = struct(); end
if nargin < 2, target = struct(); end
if nargin < 3, phys = struct(); end
if nargin < 4 || isempty(options), options = struct(); end
precision = precision_mode(options);
options.precision = precision;
rounding = [];
if isfield(options, 'round_to_fp64')
    flag = options.round_to_fp64;
    if ~(islogical(flag) || isnumeric(flag)) || ~isreal(flag) || ...
            ~isscalar(flag) || ~any(flag == [0, 1])
        error('farfield_from_currents:RoundingPolicy', 'round_to_fp64 must be true or false.');
    end
    if flag
        algorithm = option_text(options, 'algorithm', 'direct');
        backend = option_text(options, 'backend', 'serial_mcode');
        is_nufft = any(strcmp(algorithm, {'nufft','nufft_type3','type3_nufft'})) || ...
            any(strcmp(backend, {'nufft','nufft_cpu','nufft_gpu'}));
        if ~is_nufft || (isfield(options,'backend_function') && ~isempty(options.backend_function))
            error('farfield_from_currents:RoundingPolicy', ...
                'round_to_fp64 requires the built-in NUFFT backend.');
        end
        if ~any(strcmp(precision, {'fp64_compat','fp64_scaled','double_double','quad_double','mpfr'}))
            error('farfield_from_currents:PrecisionUnavailable', 'Unknown precision %s.', precision);
        end
        [source, target, phys, rounding] = drd_farfield.core.nufft_round_inputs(source, target, phys);
        rounding.requested_precision = precision;
        precision = 'fp64_compat';
        options.precision = precision;
    end
end
if ~strcmp(precision, 'fp64_compat')
    [field, info] = drd_farfield.core.farfield_transport_core(source, target, phys, options);
    return;
end
drd_farfield.core.direct_precision_payload('reject', source, target, phys);
options = configure_backend(options);
[field, info] = drd_farfield.backends.mcode.fp64_compat.farfield_from_currents_fp64_compat( ...
    source, target, phys, options);
if ~isempty(rounding)
    info.input_conversion = rounding;
    info.precision = 'fp64';
    info.precision_propagated = false;
end

function options = configure_backend(options)
if isfield(options, 'backend_function') && ~isempty(options.backend_function)
    return;
end
backend = option_text(options, 'backend', 'serial_mcode');
algorithm = option_text(options, 'algorithm', 'direct');
root = fileparts(mfilename('fullpath'));
serial_backends = {'serial_mcode', 'mcode_serial', 'mcode', 'serial'};
native_backends = {'native_cpu', 'native_cpu_serial', ...
    'native_cpu_parallel', 'openmp'};
cuda_backends = {'cuda', 'cuda_fp64', 'cuda_mixed'};
if any(strcmp(algorithm, {'nufft', 'nufft_type3', 'type3_nufft'})) || ...
        any(strcmp(backend, {'nufft', 'nufft_cpu', 'nufft_gpu'}))

    options.backend_function = @drd_farfield.backends.nufft.fp64_compat.farfield_nufft.farfield_from_currents_nufft;
    return;
end
switch backend
    case serial_backends
        options.backend = 'mcode_serial';
        return;
    case native_backends

        options.backend = 'native_cpu';
        options.backend_function = @drd_farfield.backends.native_cpu.fp64_compat.shared_native_cpu.farfield_from_currents_native_cpu;
    case cuda_backends

        options.backend = 'cuda';
        options.backend_function = @drd_farfield.backends.cuda.fp64_compat.po_cuda.farfield_from_currents_cuda;
    otherwise
        error('farfield_from_currents:BackendUnavailable', ...
            'Backend %s is not implemented for fp64_compat.', backend);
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
