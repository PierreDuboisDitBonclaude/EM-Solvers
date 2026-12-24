function [field, info] = green_modal_compiled(source, target, phys, options, precision)
%GREEN_MODAL_COMPILED Fully compiled OpenMP/CUDA ring Green evaluation.
started = tic;
calculate_E = logical(option(options, 'calculate_electric', false));
calculate_H = logical(option(options, 'calculate_magnetic', true));
calculate_J = logical(option(options, 'calculate_current', true));
if calculate_J && ~calculate_H
    error('green_surface_transfer:Options', 'Current requires magnetic output.');
end
root = drd_bor_closed_green.resource_path(fileparts(fileparts(mfilename('fullpath'))), ...
    'backends', 'native_cpu', 'quad_double');
backend = 'native_cpu_openmp';
runtime = '';
is_cuda = strcmp(option(options, 'backend', 'native_cpu'), 'cuda');
is_mpfr = strcmp(precision,'mpfr');
is_compat = strcmp(precision,'fp64_compat');
algorithm = option(options,'algorithm','direct');
if is_mpfr
    bits=option(options,'precision_bits',256);
    if ~isscalar(bits) || ~isfinite(bits) || bits<53 || bits~=fix(bits)
        error('green_surface_transfer:InvalidPrecisionBits','precision_bits must be an integer >= 53.');
    end
    root=drd_bor_closed_green.resource_path(fileparts(root),'mpfr');
    runtime=drd_bor_closed_green.resource_path(root,'runtime','windows-x64-threadsafe');
end
precision_bits=53;
if strcmp(precision,'double_double'), precision_bits=106; end
if strcmp(precision,'quad_double'), precision_bits=212; end
if is_mpfr, precision_bits=bits; end
if is_cuda
    root = drd_bor_closed_green.resource_path(fileparts(fileparts(mfilename('fullpath'))), 'backends', 'cuda');
    backend = 'cuda';
    runtime = drd_bor_closed_green.resource_path(root, 'bin', 'green_cuda_precision_backend.dll');
end
if exist('OCTAVE_VERSION', 'builtin') ~= 0

    implementation = 'green_modal_qd_oct';
else

    implementation = 'green_modal_qd_mex';
end
if is_cuda, implementation = 'green_modal_cuda_mex'; end
if is_mpfr
    implementation=strrep(implementation,'_qd_','_mpfr_');
end
if drd_bor_closed_green.native('exists', 'core/green_modal_compiled.m', implementation, 'file') == 0
    error('green_surface_transfer:QDBackendMissing', ...
        'Build the solver-local modal backend with build_green_qd.');
end
[E, H, J, selected_m, Ep, Hp, Jp] = solve_compiled(implementation, runtime, ...
    source, target, phys, options, precision, calculate_E, calculate_H, calculate_J);
Ep.precision_bits=precision_bits; Hp.precision_bits=precision_bits; Jp.precision_bits=precision_bits;
if ~calculate_E, E=[]; end
if ~calculate_H, H=[]; end
if ~calculate_J, J=[]; end
field = struct('xyz_m', double(target.xyz_m), 'E_Vpm', E, 'H_Apm', H, ...
    'J_Apm', J, 'representation', 'full_finite_distance_field', ...
    'illumination_model', 'none_all_points_evaluated', ...
    'time_convention', 'exp(+j*omega*t)');
if calculate_E && ~is_compat, field.E_precision_components=Ep; end
if calculate_H && ~is_compat, field.H_precision_components=Hp; end
if calculate_J && ~is_compat, field.J_precision_components=Jp; end
if strcmp(precision,'fp64_scaled')
    for entry={'E','H','J'}
        name=[entry{1} '_precision_components'];
        if isfield(field,name)
            p=drd_bor_closed_green.core.green_precision_payload('read',field.(name));
            scaled=drd_bor_closed_green.core.green_precision_payload('scaled',p);
            if ~isempty(scaled), field.([entry{1} '_mantissa_exponent'])=scaled; end
        end
    end
end
detail = struct('method', ['matrix_free_modal_ring_green_' backend], ...
    'geometry_precision', 'selected_precision', ...
    'selected_m', selected_m, 'precision_propagated', true, ...
    'fourier_backend', backend, ...
    'synthesis_backend', backend, ...
    'reconstruction_backend', backend);
if isfield(Hp,'observed_openmp_threads')
    detail.observed_openmp_threads=Hp.observed_openmp_threads;
    detail.openmp_enabled=Hp.openmp_enabled;
end
if is_compat, detail.geometry_precision='fp64_compat'; end
info = struct('algorithm', algorithm, 'backend', backend, ...
    'precision', precision, 'precision_bits', precision_bits, ...
    'elapsed_seconds', toc(started), 'backend_info', detail);
end

function [E, H, J, selected_m, Ep, Hp, Jp] = solve_compiled(implementation, runtime, ...
        source, target, phys, options, precision, calculate_E, ...
        calculate_H, calculate_J)
direct=strcmp(option(options,'algorithm','direct'),'direct');
if direct
    source.ring_id=ones(size(source.xyz_m,1),1);
    target.ring_id=ones(size(target.xyz_m,1),1);
    if ~isfield(target,'dS_m2'), target.dS_m2=ones(size(target.xyz_m,1),1); end
else
    validate_modal_surface(source, 'source');
    validate_modal_surface(target, 'target');
end
normal = target_normal(target, calculate_J);
axis_origin = reshape(double(option(options, 'axis_origin', ...
    option(source, 'axis_origin_xyz_m', [0, 0, 0]))), 1, []);
axis_rotation = double(option(options, 'axis_rotation', ...
    option(source, 'axis_rotation_local_to_global', eye(3))));
m_values = double(option(options, 'm_values', []));
mode_tolerance = double(option(options, ...
    'mode_relative_energy_tolerance', 1e-12));
kernel_phi_count = double(option(options, 'kernel_phi_count', []));
geometry_tolerance = double(option(options, 'geometry_tolerance', 1e-9));
if ~isequal(size(axis_origin), [1, 3]) || ...
        ~isequal(size(axis_rotation), [3, 3]) || ...
        (~isfield(options,'axis_origin_precision_components') && ...
         ~isfield(source,'axis_origin_xyz_m_precision_components') && any(~isfinite(axis_origin)))
    error('green_surface_transfer:ModalCoordinates', ...
        'Modal Ring requires a valid origin and proper rotation.');
end
if ~isempty(m_values) && (any(~isfinite(m_values(:))) || ...
        any(m_values(:) ~= round(m_values(:))))
    error('green_surface_transfer:ModalModes', ...
        'm_values must contain finite integer azimuthal orders.');
end
if ~isscalar(mode_tolerance) || ~isfinite(mode_tolerance) || ...
        mode_tolerance < 0 || mode_tolerance >= 1
    error('green_surface_transfer:ModalTolerance', ...
        'mode_relative_energy_tolerance must be in [0,1).');
end
if ~isempty(kernel_phi_count) && ...
        (any(~isfinite(kernel_phi_count(:))) || ...
        any(kernel_phi_count(:) < 3) || ...
        any(kernel_phi_count(:) ~= round(kernel_phi_count(:))))
    error('green_surface_transfer:ModalKernelPhi', ...
        'kernel_phi_count must contain integer values >= 3.');
end
if ~isscalar(geometry_tolerance) || ~isfinite(geometry_tolerance) || ...
        geometry_tolerance <= 0
    error('green_surface_transfer:ModalGeometryTolerance', ...
        'geometry_tolerance must be a positive finite scalar.');
end
if ~isfield(source, 'J_Apm') || ...
        ~isequal(size(source.J_Apm), size(source.xyz_m)) || ...
        any(~isfinite(source.J_Apm(:)))
    error('green_surface_transfer:ModalCurrent', ...
        'source.J_Apm must be a finite source_count-by-3 array.');
end
% Numerical geometry validation and transformations use selected arithmetic in the core.
selector=precision;
if strcmp(precision,'fp64_compat')
    tail={struct(),direct}; current=[];
else
    tail={drd_bor_closed_green.core.green_parameter_payloads(source,target,phys,options),direct};
    current=drd_bor_closed_green.core.green_current_payload(source);
end
if strcmp(precision,'mpfr'), selector=option(options,'precision_bits',256); end
[E, H, J, selected_m, Ep, Hp, Jp] = drd_bor_closed_green.native('call', 'core/green_modal_compiled.m', implementation, ...
    double(source.xyz_m), complex(double(source.J_Apm)), ...
    double(source.dS_m2(:)), double(source.ring_id(:)), ...
    double(target.xyz_m), normal, double(target.dS_m2(:)), ...
    double(target.ring_id(:)), axis_origin, axis_rotation, ...
    m_values(:).', mode_tolerance, ...
    kernel_phi_count(:), geometry_tolerance, phys.f, phys.k, phys.mu_0, ...
    calculate_E, calculate_H, calculate_J, selector, runtime, current,tail{:});
end

function validate_modal_surface(surface, name)
required = {'xyz_m', 'dS_m2', 'ring_id'};
if ~isstruct(surface) || ~all(isfield(surface, required))
    error('green_surface_transfer:ModalSurface', ...
        '%s requires xyz_m, dS_m2 and ring_id.', name);
end
count = size(surface.xyz_m, 1);
if size(surface.xyz_m, 2) ~= 3 || numel(surface.dS_m2) ~= count || ...
        numel(surface.ring_id) ~= count || isempty(surface.xyz_m) || ...
        (~isfield(surface,'xyz_m_precision_components') && any(~isfinite(surface.xyz_m(:)))) || ...
        (~isfield(surface,'dS_m2_precision_components') && ...
        (any(~isfinite(surface.dS_m2(:))) || any(surface.dS_m2(:) <= 0))) || ...
        any(~isfinite(surface.ring_id(:))) || ...
        any(surface.ring_id(:) < 1) || ...
        any(surface.ring_id(:) ~= round(surface.ring_id(:)))
    error('green_surface_transfer:ModalSurface', ...
        '%s Modal Ring arrays are inconsistent or invalid.', name);
end
end

function normal = target_normal(target, required)
normal = zeros(size(target.xyz_m));
if isfield(target, 'normal_xyz') && ~isempty(target.normal_xyz)
    normal = double(target.normal_xyz);
end
if required && (~isequal(size(normal), size(target.xyz_m)) || ...
        (~isfield(target,'normal_xyz_precision_components') && ...
         (any(~isfinite(normal(:))) || any(max(abs(normal),[],2)==0))))
    error('green_surface_transfer:TargetNormal', ...
        'target.normal_xyz must match target.xyz_m and be nonzero.');
end
end

function value = text_option(input, name, fallback)
value = lower(strtrim(char(option(input, name, fallback))));
end

function value = option(input, name, fallback)
value = fallback;
if isstruct(input) && isfield(input, name) && ~isempty(input.(name))
    value = input.(name);
end
end
