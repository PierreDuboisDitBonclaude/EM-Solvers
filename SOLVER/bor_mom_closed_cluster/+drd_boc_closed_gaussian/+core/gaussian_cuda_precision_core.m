function [E, H, J, detail] = gaussian_cuda_precision_core( ...
        source, xyz, normal, calculate_current, far, polarization, ...
        phys, options, precision)
%GAUSSIAN_CUDA_PRECISION_CORE Solver-local CUDA Gaussian implementation.
if ~strcmp(precision,'fp64_compat')
    target=struct('xyz_m',xyz,'normal_xyz',normal);
    polarizations={'linear_x','linear_y','rhcp','lhcp'};
    source.polarization=polarizations{polarization};
    options.calculate_current=calculate_current; options.backend='cuda';
    options.evaluation='near'; if far, options.evaluation='far'; end
    [field,info]=drd_boc_closed_gaussian.core.gaussian_precision_compiled(source,target,phys,options,precision);
    E=field.E_Vpm; H=field.H_Apm; J=field.J_Apm;
    detail=info.backend_info; detail.evaluated_model=field.evaluated_model;
    for name={'E_precision_components','H_precision_components','J_precision_components'}
        if isfield(field,name{1}), detail.(name{1})=field.(name{1}); end
    end
    detail.normalization_precision_components=info.normalization_precision_components;
    detail.unnormalized_power_precision_components=info.unnormalized_power_precision_components;
    return;
end
solver_root = fileparts(fileparts(mfilename('fullpath')));
cuda_root = drd_boc_closed_gaussian.resource_path(solver_root, 'backends', 'cuda');
if exist('OCTAVE_VERSION', 'builtin') ~= 0
    binary_root = drd_boc_closed_gaussian.resource_path(cuda_root, 'bin', 'octave');
else
    binary_root = drd_boc_closed_gaussian.resource_path(cuda_root, 'bin', 'matlab');
end

implementation = 'gaussian_cuda_precision_mex';
library = drd_boc_closed_gaussian.resource_path(cuda_root, 'bin', ...
    'gaussian_cuda_precision_backend.dll');
if drd_boc_closed_gaussian.native('exists', 'core/gaussian_cuda_precision_core.m', implementation, 'file') == 0 || drd_boc_closed_gaussian.native('exists', 'core/gaussian_cuda_precision_core.m', library, 'file') ~= 2
    error('gaussian_source:CUDABackendMissing', ...
        ['Build the solver-local precision backend with ', ...
         'build_gaussian_cuda_precision.']);
end

power = double(option(source, 'radiated_power_w', 4 .* pi));
precision_code = 0;
[nodes,weights]=drd_boc_closed_gaussian.core.lgwt(128,-1,1);
[E, H, J, Er, Ei, Hr, Hi, Jr, Ji, Eexponent, Hexponent, ...
    Jexponent, parameter_components, parameter_exponents, ...
    parameter_visible, timing] = drd_boc_closed_gaussian.native('call', 'core/gaussian_cuda_precision_core.m', implementation, library, ...
    double(xyz), reshape(double(source.position_xyz_m), 1, 3), ...
    double(source.rotation_local_to_global), double(source.taper_db), ...
    double(source.taper_angle_deg), polarization, logical(far), ...
    double(phys.k), double(phys.eta_0_imp), power, double(normal), ...
    double(nodes(:)), double(weights(:)), logical(calculate_current), ...
    precision_code);

detail = struct('evaluated_model', model_name(far), ...
    'normalization_constant', parameter_visible(1), ...
    'unnormalized_power_w', parameter_visible(2), ...
    'b_m', parameter_visible(3), 'precision', precision, ...
    'backend', 'cuda', 'precision_propagated', ...
    ~strcmp(precision, 'fp64_compat'), 'backend_info', struct( ...
    'implementation', 'native_cuda', 'kernel_seconds', timing(1), ...
    'target_point_count', timing(2)));
end

function value = model_name(far)
if far
    value = 'gaussian_farfield';
else
    value = 'gaussian_nearfield_heras_csp';
end
end

function value = option(input, name, fallback)
value = fallback;
if isstruct(input) && isfield(input, name) && ~isempty(input.(name))
    value = input.(name);
end
end
