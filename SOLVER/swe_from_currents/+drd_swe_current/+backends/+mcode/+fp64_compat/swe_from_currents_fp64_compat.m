function [swe_model, info] = swe_from_currents_fp64_compat(source, expansion, phys, options)
%SWE_FROM_CURRENTS Project ring-sampled electric currents to Hansen modes.
%
% [MODEL, INFO] = SWE_FROM_CURRENTS(SOURCE, EXPANSION, PHYS, OPTIONS)
%
% SOURCE.xyz_m       Ns-by-3 global source points [m]
% SOURCE.J_Apm       Ns-by-3 complex electric surface currents [A/m]
% SOURCE.dS_m2       Ns-by-1 complete quadrature weights [m^2]
% SOURCE.ring_id     Ns-by-1 positive ring identifiers
%
% EXPANSION.center_xyz_m             1-by-3 global SWE center [m]
% EXPANSION.minimum_sphere_radius_m  enclosing source radius [m]
% EXPANSION.order_N                  maximum Hansen degree
% EXPANSION.max_abs_m                optional explicit maximum |m|
%
% OPTIONS.radial_function may provide the numerical radial kernel.  It is
% called as RADIAL_FUNCTION(N, KR, OPTIONS) and must return the two regular
% Hansen radial arrays plus an execution-detail struct.  Omitting it selects
% the independent high-order M-code implementation.
%
% The serial M-code backend implements the same complete-ring Hansen
% projection as the historical native CPU and CUDA projectors.  Currents
% supplied in the public exp(+iwt) convention are conjugated before the
% internal exp(-iwt) modal projection.

if nargin < 4 || isempty(options)
    options = struct();
end
validate_phys(phys, isfield(options,'current_transport'));
source = validate_source(source);
expansion = validate_expansion(expansion);

backend = text_option(options, 'backend', 'serial_mcode');
if isfield(options, 'backend_function') && ~isempty(options.backend_function)
    if ~isa(options.backend_function, 'function_handle')
        error('swe_from_currents:BackendFunction', ...
            'options.backend_function must be a function handle.');
    end
    [swe_model, info] = options.backend_function( ...
        source, expansion, phys, options);
    return;
end
has_internal_coefficient_backend = isfield(options, ...
    'coefficient_backend_function') && ...
    ~isempty(options.coefficient_backend_function);
has_internal_radial_backend = isfield(options, 'radial_function') && ...
    ~isempty(options.radial_function);
has_internal_projector_backend = isfield(options, ...
    'projector_function') && ~isempty(options.projector_function);
if ~strcmp(backend, 'serial_mcode') && ...
        ~has_internal_coefficient_backend && ...
        ~has_internal_radial_backend && ~has_internal_projector_backend
    error('swe_from_currents:Backend', ...
        ['The isolated M-code solver supports backend=serial_mcode. ', ...
         'Pass a native backend through options.backend_function.']);
end

[origin, rotation_local_to_global] = source_frame(source);
xyz_local = bsxfun(@minus, source.xyz_m, origin) * ...
    rotation_local_to_global;
current_local = source.J_Apm * rotation_local_to_global;
center_global = expansion.center_xyz_m;
center_local = (center_global - origin) * rotation_local_to_global;
relative_geometry = bsxfun(@minus, xyz_local, center_local);
geometry_exponent=0;
if isfield(options,'current_transport')
    if isfield(options,'current_geometry')
        relative_geometry=options.current_geometry;geometry_exponent=options.current_geometry_exponent;
    else
        [relative_geometry,geometry_exponent] = drd_swe_current.core.swe_current_transport('geometry',options.current_transport,false,false);
    end
end
source_radius = sqrt(sum(relative_geometry.^2, 2));
actual_radius = max(source_radius);
minimum_radius = expansion.minimum_sphere_radius_m;
if isfield(options,'current_transport_minimum_sphere')
    minimum_radius=drd_swe_current.core.swe_current_transport('view',options.current_transport_minimum_sphere,geometry_exponent);
end
if minimum_radius + 1e-11 * max(1, actual_radius) < actual_radius
    error('swe_from_currents:Sphere', ...
        'minimum_sphere_radius_m does not enclose every source point.');
end

input_convention = source_time_convention(source, options);
if strcmp(input_convention, 'exp(+iwt)')
    current_local = conj(current_local);
    convention_conversion = 'complex_conjugated_to_exp(-iwt)';
elseif strcmp(input_convention, 'exp(-iwt)')
    convention_conversion = 'none';
else
    error('swe_from_currents:TimeConvention', ...
        'Use time_convention exp(+iwt) or exp(-iwt).');
end

N = expansion.order_N;
strict_phi_nyquist = logical_option(options, 'strict_phi_nyquist', true);
preparation_started = tic;
if isfield(options,'current_transport')
    ring = prepare_ring_spectrum(relative_geometry, current_local, source.dS_m2, ...
        source.ring_id, [0,0,0], N, strict_phi_nyquist, phys.k);
else
    ring = prepare_ring_spectrum(xyz_local, current_local, source.dS_m2, ...
        source.ring_id, center_local, N, strict_phi_nyquist, phys.k);
end
ring.geometry_exponent2=geometry_exponent;
if geometry_exponent~=0
    actual_radius=pow2(actual_radius,geometry_exponent);
    minimum_radius=pow2(minimum_radius,geometry_exponent);
end
preparation_seconds = toc(preparation_started);

mode_policy = text_option(options, 'mode_policy', 'all');
relative_tolerance = numeric_option(options, ...
    'mode_relative_energy_tolerance', 1e-24);
precise_spectrum_detail=[];
if isfield(options,'current_transport') && strcmp(mode_policy,'adaptive') && ...
        ~isfield(expansion,'max_abs_m')
    spectrum_options=options; spectrum_options.spectrum_only=true;
    if ~isfield(spectrum_options,'precision_bits'), spectrum_options.precision_bits=256; end
    spectrum_source=struct('ring_id',source.ring_id, 'xyz_local_m',xyz_local, ...
        'current_local_Apm',current_local,'dS_m2',source.dS_m2, ...
        'center_local_xyz_m',center_local);
    if strcmp(options.precision,'mpfr')
        energies=drd_swe_current.backends.native_cpu.mpfr.swe_from_currents_mpfr_native_projector( ...
            N,phys,spectrum_source,ring.m_values,spectrum_options);
        ring.precise_energy=real(energies(:,1));
    elseif any(strcmp(options.backend,{'native_cpu','cuda'}))&& ...
            strcmp(text_option(options,'precision_preparation','backend'),'backend')
        [ring.precise_energy,precise_spectrum_detail]=drd_swe_current.core.swe_current_acceleration( ...
            'spectrum',spectrum_source,ring.m_values,N,spectrum_options);
    else
        ring.precise_energy=drd_swe_current.core.swe_from_currents_expansion_core( ...
            N,phys,spectrum_source,ring.m_values,spectrum_options);
    end
end
[active_m, mode_detail] = select_modes( ...
    ring, expansion, mode_policy, relative_tolerance);
if ~isempty(precise_spectrum_detail)
    mode_detail.precise_spectrum_seconds=precise_spectrum_detail.wall_seconds;
    mode_detail.precise_spectrum_backend=options.backend;
    mode_detail.precise_spectrum_kernel_seconds=precise_spectrum_detail.spectrum_seconds;
end
[resolved, mode_columns] = ismember(active_m, ring.m_values);
if ~all(resolved)
    error('swe_from_currents:ModeMap', ...
        'An active mode is absent from the resolved ring spectrum.');
end

kernel_variant = text_option(options, 'kernel_variant', 'high_order_blocked');
if ~strcmp(kernel_variant, 'high_order_blocked')
    error('swe_from_currents:KernelVariant', ...
        'The only public kernel_variant is high_order_blocked.');
end
has_radial_backend = isfield(options, 'radial_function') && ...
    ~isempty(options.radial_function);
if has_radial_backend && ~isa(options.radial_function, 'function_handle')
    error('swe_from_currents:RadialFunction', ...
        'options.radial_function must be a function handle.');
end
has_projector = isfield(options, 'projector_function') && ...
    ~isempty(options.projector_function);
if has_projector
    if ~isa(options.projector_function, 'function_handle')
        error('swe_from_currents:ProjectorFunction', ...
            'options.projector_function must be a function handle.');
    end
end
block_size = radial_block_size(options, N, numel(active_m), ring.count);
Q1_active = complex(zeros(numel(active_m), N));
Q2_active = complex(zeros(numel(active_m), N));
Q1_compensation = complex(zeros(size(Q1_active)));
Q2_compensation = complex(zeros(size(Q2_active)));
block_detail = cell(ceil(ring.count ./ block_size), 1);
radial_detail = cell(size(block_detail));
radial_seconds = 0;
projection_seconds = 0;
block_number = 0;
has_coefficient_backend = isfield(options, ...
    'coefficient_backend_function') && ...
    ~isempty(options.coefficient_backend_function);
Q_precision = [];
if has_coefficient_backend
    if ~isa(options.coefficient_backend_function, 'function_handle')
        error('swe_from_currents:CoefficientBackendFunction', ...
            'options.coefficient_backend_function must be a function handle.');
    end
    raw_projection = struct('xyz_local_m', xyz_local, ...
        'current_local_Apm', current_local, ...
        'dS_m2', source.dS_m2, 'ring_id', source.ring_id, ...
        'center_local_xyz_m', center_local);
    projection_started = tic;
    [Q1_active, Q2_active, precision_detail] = ...
        options.coefficient_backend_function( ...
            N, phys, raw_projection, active_m, options);
    projection_seconds = toc(projection_started);
    if isfield(precision_detail, 'Q1_precision') && ...
            isfield(precision_detail, 'Q2_precision')
        Q_precision = make_precision_payload(precision_detail, ...
            active_m, N);
        precision_detail = rmfield(precision_detail, ...
            {'Q1_precision', 'Q2_precision'});
    end
    expected = [numel(active_m), N];
    if ~isequal(size(Q1_active), expected) || ...
            ~isequal(size(Q2_active), expected) || ...
            (isempty(Q_precision) && (any(~isfinite(real(Q1_active(:)))) || ...
            any(~isfinite(imag(Q1_active(:)))) || ...
            any(~isfinite(real(Q2_active(:)))) || ...
            any(~isfinite(imag(Q2_active(:))))))
        error('swe_from_currents:CoefficientBackendOutput', ...
            'The coefficient backend returned invalid Hansen arrays.');
    end
    block_number = 1;
    block_detail = {precision_detail};
    radial_detail = {precision_detail};
else
    for first_ring = 1:block_size:ring.count
        block_number = block_number + 1;
        indices = first_ring:min(ring.count, first_ring + block_size - 1);
        ring_part = slice_ring(ring, indices);
        radial_started = tic;
        if has_radial_backend
            [regular_j, regular_j2, radial_block_detail] = ...
                options.radial_function(N, ring_part.kr, options);
            validate_radial_block(regular_j, regular_j2, ...
                numel(ring_part.kr), N);
        else
            [regular_j, regular_j2] = regular_radial(N, ring_part.kr);
            radial_block_detail = struct('implementation', ...
                'mcode_high_order');
        end
        radial_seconds = radial_seconds + toc(radial_started);
        radial_detail{block_number} = radial_block_detail;
        projection_started = tic;
        if has_projector
            [Q1_part, Q2_part, detail] = options.projector_function( ...
                N, phys, ring_part, mode_columns, active_m, ...
                regular_j, regular_j2, options);
        else
            [Q1_part, Q2_part] = project_serial( ...
                N, phys, ring_part, mode_columns, active_m, ...
                regular_j, regular_j2);
            detail = struct('implementation', 'serial_mcode');
        end
        projection_seconds = projection_seconds + toc(projection_started);
        [Q1_active, Q1_compensation] = compensated_add( ...
            Q1_active, Q1_compensation, Q1_part);
        [Q2_active, Q2_compensation] = compensated_add( ...
            Q2_active, Q2_compensation, Q2_part);
        block_detail{block_number} = detail;
    end
end
projection_detail = struct('implementation', kernel_variant, ...
    'block_size', block_size, 'block_count', block_number, ...
    'blocks', {block_detail});

storage = text_option(options, 'coefficient_storage', 'dense');
if strcmp(storage, 'sparse_m')
    Q = drd_swe_current.core.swe_from_currents_sparse_modes( ...
        N, active_m, Q1_active.', Q2_active.', ~isempty(Q_precision));
    Q.storage = 'sparse_m';
    Q.center_xyz_m = center_local;
    Q.time_convention = 'exp(-iwt)';
elseif strcmp(storage, 'dense')
    Q1 = complex(zeros(2*N + 1, N));
    Q2 = complex(zeros(2*N + 1, N));
    dense_rows = active_m + N + 1;
    Q1(dense_rows, :) = Q1_active;
    Q2(dense_rows, :) = Q2_active;
    Q = complex(zeros(2, 2*N + 1, N));
    Q(1, :, :) = reshape(Q1, 1, 2*N + 1, N);
    Q(2, :, :) = reshape(Q2, 1, 2*N + 1, N);
else
    error('swe_from_currents:Storage', ...
        'coefficient_storage must be dense or sparse_m.');
end

plan = struct( ...
    'api_version', 1, ...
    'domain', 'electric_surface_current', ...
    'N', N, ...
    'M', explicit_max_abs_m(expansion), ...
    'c', 3, ...
    'phys', phys, ...
    'center_xyz_m', center_local, ...
    'minimum_sphere_radius_m', minimum_radius, ...
    'source_radius_m', actual_radius, ...
    'time_convention', 'exp(+iwt)', ...
    'strict_phi_nyquist', strict_phi_nyquist, ...
    'mode_relative_energy_tolerance', relative_tolerance, ...
    'coefficient_storage', storage);

total_power_w = 0.5*(sum(abs(Q1_active(:)).^2) + ...
    sum(abs(Q2_active(:)).^2));

swe_model = struct( ...
    'format_id', 'drd_standalone_hansen_swe', ...
    'schema_version', 1, ...
    'plan', plan, ...
    'Q', Q, ...
    'order_N', N, ...
    'm_values', active_m, ...
    'center_xyz_m', center_global, ...
    'center_local_xyz_m', center_local, ...
    'minimum_valid_radius_m', minimum_radius, ...
    'actual_source_radius_m', actual_radius, ...
    'rotation_local_to_global', rotation_local_to_global, ...
    'translation_xyz_m', origin, ...
    'coefficient_storage', storage, ...
    'coefficient_time_convention', 'exp(-iwt)', ...
    'public_time_convention', 'exp(+j*omega*t)', ...
    'total_power_w', total_power_w, ...
    'coefficient_convention', ...
        'power_normalized_hansen_Q_smn_c3_hankel1');
if ~isempty(Q_precision)
    swe_model.Q_precision = Q_precision;
    if strcmp(Q_precision.precision, 'fp64_scaled') && ...
            logical_option(options, 'return_scaled_output', false)
        swe_model.Q_mantissa_exponent = struct( ...
            'format', 'HANSEN_Q_BASE2_SCALED_COMPLEX_FP64', ...
            'm_values', active_m, ...
            'Q1', legacy_scaled_family(Q_precision.Q1), ...
            'Q2', legacy_scaled_family(Q_precision.Q2));
    end
end

reported_precision = 'fp64';
if has_coefficient_backend && isfield(precision_detail, 'precision')
    reported_precision = char(precision_detail.precision);
end
info = struct( ...
    'algorithm', 'ring_hansen_projection_high_order_blocked', ...
    'backend', backend, ...
    'precision', reported_precision, ...
    'N', N, ...
    'source_point_count', size(source.xyz_m, 1), ...
    'ring_count', ring.count, ...
    'source_radius_m', actual_radius, ...
    'phi_point_count_min', min(ring.phi_point_count), ...
    'phi_point_count_max', max(ring.phi_point_count), ...
    'resolved_m_min', ring.m_values(1), ...
    'resolved_m_max', ring.m_values(end), ...
    'active_m', active_m, ...
    'active_mode_count', numel(active_m), ...
    'mode_selection', mode_detail, ...
    'coefficient_storage', storage, ...
    'total_power_w', total_power_w, ...
    'power_definition', 'P=0.5*sum(abs(Q_smn).^2)', ...
    'input_time_convention', input_convention, ...
    'convention_conversion', convention_conversion, ...
    'preparation_seconds', preparation_seconds, ...
    'radial_seconds', radial_seconds, ...
    'radial_backend', coefficient_backend_name(options, ...
        has_coefficient_backend, radial_backend_name( ...
        options, has_radial_backend)), ...
    'radial_detail', {radial_detail}, ...
    'projection_seconds', projection_seconds, ...
    'projection_backend', coefficient_backend_name(options, ...
        has_coefficient_backend, projection_backend_name( ...
        options, has_projector)), ...
    'projection_detail', projection_detail, ...
    'formula', ['Q_smn=-k*sqrt(eta)*integral(', ...
        'conj(F_smn^(1))*J dS)']);
end

function value = legacy_scaled_family(input)
real_limb = input.real_limb(:, :, 1);
imag_limb = input.imag_limb(:, :, 1);
real_exponent = int64(input.real_exponent2(:, :, 1));
imag_exponent = int64(input.imag_exponent2(:, :, 1));
common_exponent = max(real_exponent, imag_exponent);
only_real = real_limb ~= 0 & imag_limb == 0;
only_imag = imag_limb ~= 0 & real_limb == 0;
common_exponent(only_real) = real_exponent(only_real);
common_exponent(only_imag) = imag_exponent(only_imag);
real_mantissa = zeros(size(real_limb));
imag_mantissa = zeros(size(imag_limb));
real_nonzero = real_limb ~= 0;
imag_nonzero = imag_limb ~= 0;
real_mantissa(real_nonzero) = real_limb(real_nonzero) .* ...
    pow2(double(real_exponent(real_nonzero) - ...
    common_exponent(real_nonzero)));
imag_mantissa(imag_nonzero) = imag_limb(imag_nonzero) .* ...
    pow2(double(imag_exponent(imag_nonzero) - ...
    common_exponent(imag_nonzero)));
value = struct('mantissa', complex(real_mantissa, imag_mantissa), ...
    'exponent2', common_exponent);
end

function payload = make_precision_payload(detail, active_m, N)
first = validate_precision_array(detail.Q1_precision, active_m, N, 'Q1');
second = validate_precision_array(detail.Q2_precision, active_m, N, 'Q2');
if ~strcmp(first.precision, second.precision) || ...
        first.precision_bits ~= second.precision_bits || ...
        first.component_count ~= second.component_count
    error('swe_from_currents:PrecisionPayload', ...
        'Q1 and Q2 precision payloads are incompatible.');
end
payload = struct( ...
    'format_id', 'drd_hansen_q_binary_limb_v1', ...
    'precision', first.precision, ...
    'precision_bits', first.precision_bits, ...
    'component_count', first.component_count, ...
    'storage', 'active_m', ...
    'order_N', N, ...
    'm_values', reshape(double(active_m), 1, []), ...
    'Q1', first, ...
    'Q2', second, ...
    'coefficient_convention', ...
        'power_normalized_hansen_Q_smn_c3_hankel1');
end

function value = validate_precision_array(value, active_m, N, name)
required = {'format_id', 'precision', 'precision_bits', 'component_count', ...
    'real_limb', 'real_exponent2', 'imag_limb', 'imag_exponent2'};
if ~isstruct(value) || ~isscalar(value) || ~all(isfield(value, required))
    error('swe_from_currents:PrecisionPayload', ...
        '%s precision payload is incomplete.', name);
end
expected = [numel(active_m), N];
limb_size = size(value.real_limb);
if numel(limb_size) < 3, limb_size(3) = 1; end
imag_limb_size = size(value.imag_limb);
if numel(imag_limb_size) < 3, imag_limb_size(3) = 1; end
real_exponent_size = size(value.real_exponent2);
if numel(real_exponent_size) < 3, real_exponent_size(3) = 1; end
imag_exponent_size = size(value.imag_exponent2);
if numel(imag_exponent_size) < 3, imag_exponent_size(3) = 1; end
if ~isequal(limb_size(1:2), expected) || ...
        limb_size(3) ~= double(value.component_count) || ...
        ~isequal(imag_limb_size, limb_size) || ...
        ~isequal(real_exponent_size, limb_size) || ...
        ~isequal(imag_exponent_size, limb_size)
    error('swe_from_currents:PrecisionPayload', ...
        '%s precision payload has inconsistent dimensions.', name);
end
if any(~isfinite(value.real_limb(:))) || any(~isfinite(value.imag_limb(:)))
    error('swe_from_currents:PrecisionPayload','Hansen mantissas must be finite.');
end
value.precision = lower(strtrim(char(value.precision)));
value.precision_bits = double(value.precision_bits);
value.component_count = double(value.component_count);
end

function name = coefficient_backend_name(options, active, fallback)
name = fallback;
if active
    name = text_option(options, 'backend', 'native_cpu');
end
end

function source = validate_source(source)
if ~isstruct(source) || ~isscalar(source)
    error('swe_from_currents:Source', 'source must be a scalar struct.');
end
required = {'xyz_m', 'J_Apm', 'dS_m2', 'ring_id'};
for index = 1:numel(required)
    if ~isfield(source, required{index})
        error('swe_from_currents:Source', ...
            'source.%s is required.', required{index});
    end
end
source.xyz_m = double(source.xyz_m);
source.J_Apm = complex(double(source.J_Apm));
source.dS_m2 = double(source.dS_m2(:));
source.ring_id = double(source.ring_id(:));
point_count = size(source.xyz_m, 1);
if point_count < 1 || size(source.xyz_m, 2) ~= 3 || ...
        ~isequal(size(source.J_Apm), [point_count, 3]) || ...
        numel(source.dS_m2) ~= point_count || ...
        numel(source.ring_id) ~= point_count
    error('swe_from_currents:SourceShape', ...
        'Source arrays have inconsistent dimensions.');
end
if any(~isfinite(source.xyz_m(:))) || ...
        any(~isfinite(real(source.J_Apm(:)))) || ...
        any(~isfinite(imag(source.J_Apm(:)))) || ...
        any(~isfinite(source.dS_m2)) || any(source.dS_m2 <= 0) || ...
        any(source.ring_id < 1) || ...
        any(source.ring_id ~= round(source.ring_id))
    error('swe_from_currents:SourceFinite', ...
        'Source values must be finite, dS positive and ring_id integral.');
end
end

function expansion = validate_expansion(expansion)
if ~isstruct(expansion) || ~isscalar(expansion)
    error('swe_from_currents:Expansion', ...
        'expansion must be a scalar struct.');
end
required = {'center_xyz_m', 'minimum_sphere_radius_m', 'order_N'};
for index = 1:numel(required)
    if ~isfield(expansion, required{index})
        error('swe_from_currents:Expansion', ...
            'expansion.%s is required.', required{index});
    end
end
expansion.center_xyz_m = reshape(double(expansion.center_xyz_m), 1, 3);
expansion.minimum_sphere_radius_m = ...
    double(expansion.minimum_sphere_radius_m);
expansion.order_N = double(expansion.order_N);
if any(~isfinite(expansion.center_xyz_m)) || ...
        ~isscalar(expansion.minimum_sphere_radius_m) || ...
        ~isfinite(expansion.minimum_sphere_radius_m) || ...
        expansion.minimum_sphere_radius_m <= 0 || ...
        ~isscalar(expansion.order_N) || ~isfinite(expansion.order_N) || ...
        expansion.order_N < 1 || expansion.order_N ~= round(expansion.order_N)
    error('swe_from_currents:Expansion', ...
        'Invalid expansion center, radius or order.');
end
if isfield(expansion, 'max_abs_m') && ~isempty(expansion.max_abs_m)
    expansion.max_abs_m = double(expansion.max_abs_m);
    if ~isscalar(expansion.max_abs_m) || ...
            ~isfinite(expansion.max_abs_m) || expansion.max_abs_m < 0 || ...
            expansion.max_abs_m ~= round(expansion.max_abs_m) || ...
            expansion.max_abs_m > expansion.order_N
        error('swe_from_currents:Expansion', ...
            'max_abs_m must be an integer in [0, order_N].');
    end
end
end

function validate_phys(phys, precise)
if ~isstruct(phys) || ~isscalar(phys)
    error('swe_from_currents:Physics', 'phys must be a scalar struct.');
end
required = {'f', 'k', 'mu_0', 'eps_0', 'eta_0_imp', ...
    'eta_0_admit', 'lambda', 'c'};
for index = 1:numel(required)
    name = required{index};
    if ~isfield(phys, name) || ~isnumeric(phys.(name)) || ...
            ~isscalar(phys.(name)) || ~isreal(phys.(name)) || ...
            ~isfinite(phys.(name)) || phys.(name) <= 0
        error('swe_from_currents:Physics', ...
            'phys.%s must be positive finite real.', name);
    end
end
if precise, return; end
expected_k = 2*pi*phys.f/phys.c;
if abs(phys.k - expected_k)/max(abs(expected_k), realmin) > 1e-10
    error('swe_from_currents:Physics', ...
        'phys.k is inconsistent with phys.f and phys.c.');
end
end

function [origin, rotation] = source_frame(source)
origin = [0, 0, 0];
rotation = eye(3);
if isfield(source, 'axis_origin_xyz_m') && ...
        ~isempty(source.axis_origin_xyz_m)
    origin = reshape(double(source.axis_origin_xyz_m), 1, 3);
end
if isfield(source, 'axis_rotation_local_to_global') && ...
        ~isempty(source.axis_rotation_local_to_global)
    rotation = double(source.axis_rotation_local_to_global);
end
if any(~isfinite(origin)) || ~isequal(size(rotation), [3, 3]) || ...
        any(~isfinite(rotation(:))) || ...
        norm(rotation.'*rotation - eye(3), 'fro') > 1e-8 || ...
        det(rotation) < 0
    error('swe_from_currents:Frame', ...
        'The source frame must be a proper orthonormal rotation.');
end
end

function convention = source_time_convention(source, options)
convention = 'exp(+iwt)';
if isfield(source, 'time_convention') && ~isempty(source.time_convention)
    convention = char(source.time_convention);
elseif isfield(options, 'time_convention') && ~isempty(options.time_convention)
    convention = char(options.time_convention);
end
convention = strtrim(convention);
end

function ring = prepare_ring_spectrum( ...
        xyz, current, weights, ring_index, center, N, strict, k)
ring_ids = unique(ring_index, 'stable');
ring_count = numel(ring_ids);
[row_order, row_start] = group_ring_rows(ring_index, ring_ids);
ring_phi_count = diff(row_start);
maximum_resolved_global = min(N, max(floor((ring_phi_count - 1)./2)));
m_values = (-maximum_resolved_global:maximum_resolved_global).';
mode_count = numel(m_values);
radius = zeros(ring_count, 1);
theta = zeros(ring_count, 1);
phi_count = zeros(ring_count, 1);
J_r = complex(zeros(ring_count, mode_count));
J_theta = complex(zeros(ring_count, mode_count));
J_phi = complex(zeros(ring_count, mode_count));

for ring_number = 1:ring_count
    rows = row_order(row_start(ring_number):row_start(ring_number + 1) - 1);
    relative = bsxfun(@minus, xyz(rows, :), center);
    point_radius = sqrt(sum(relative.^2, 2));
    if any(point_radius <= 0)
        error('swe_from_currents:OriginOnSource', ...
            'The expansion center must not coincide with a source point.');
    end
    point_theta = acos(max(-1, min(1, relative(:, 3)./point_radius)));
    point_phi = atan2(relative(:, 2), relative(:, 1));
    point_phi(point_phi < 0) = point_phi(point_phi < 0) + 2*pi;
    [point_phi, order] = sort(point_phi);
    point_radius = point_radius(order);
    point_theta = point_theta(order);
    point_weights = weights(rows(order));
    point_current = current(rows(order), :);

    count = numel(rows);
    phi_count(ring_number) = count;
    radius(ring_number) = mean(point_radius);
    theta(ring_number) = mean(point_theta);
    geometric_tolerance = 2e-10*max(1, radius(ring_number));
    if max(abs(point_radius - radius(ring_number))) > geometric_tolerance || ...
            max(abs(point_theta - theta(ring_number))) > 2e-10
        error('swe_from_currents:RingGeometry', ...
            'Each ring must have constant radius and theta about the center.');
    end
    expected_step = 2*pi/count;
    if count > 1 && max(abs(diff(point_phi) - expected_step)) > 2e-9
        error('swe_from_currents:RingPhi', ...
            'Each ring requires uniform azimuth sampling.');
    end
    if strict && count < 2*N + 1
        error('swe_from_currents:RingNyquist', ...
            ['Ring %d has %d azimuth points, but %d are required to ', ...
             'retain m=-N...N without a symmetry assumption.'], ...
            ring_number, count, 2*N + 1);
    end

    st = sin(point_theta);
    ct = cos(point_theta);
    cp = cos(point_phi);
    sp = sin(point_phi);
    jr = point_current(:, 1).*st.*cp + ...
        point_current(:, 2).*st.*sp + point_current(:, 3).*ct;
    jt = point_current(:, 1).*ct.*cp + ...
        point_current(:, 2).*ct.*sp - point_current(:, 3).*st;
    jp = -point_current(:, 1).*sp + point_current(:, 2).*cp;

    jr_fft = fft(jr.*point_weights);
    jt_fft = fft(jt.*point_weights);
    jp_fft = fft(jp.*point_weights);
    maximum_resolved = min(N, floor((count - 1)/2));
    resolved_m = -maximum_resolved:maximum_resolved;
    fft_index = mod(resolved_m, count) + 1;
    columns = resolved_m + maximum_resolved_global + 1;
    phase = exp(-1i*resolved_m*point_phi(1));
    J_r(ring_number, columns) = phase.*jr_fft(fft_index).';
    J_theta(ring_number, columns) = phase.*jt_fft(fft_index).';
    J_phi(ring_number, columns) = phase.*jp_fft(fft_index).';
end

ring = struct( ...
    'count', ring_count, ...
    'radius', radius, ...
    'theta', theta, ...
    'kr', k*radius, ...
    'phi_point_count', phi_count, ...
    'J_r', J_r, ...
    'J_theta', J_theta, ...
    'J_phi', J_phi, ...
    'm_values', m_values);
end

function [row_order, row_start] = group_ring_rows(ring_index, ring_ids)
point_count = numel(ring_index);
if all(diff(ring_index) >= 0)
    row_order = (1:point_count).';
    row_start = [1; find(diff(ring_index) ~= 0) + 1; point_count + 1];
    if numel(row_start) ~= numel(ring_ids) + 1
        error('swe_from_currents:RingIndex', ...
            'Ring-index grouping is inconsistent.');
    end
    return;
end
[~, group] = ismember(ring_index, ring_ids);
[~, row_order] = sort(group);
counts = accumarray(group, 1, [numel(ring_ids), 1]);
row_start = [1; 1 + cumsum(counts)];
end

function [active_m, detail] = select_modes( ...
        ring, expansion, policy, relative_tolerance)
all_m = ring.m_values(:);
energy = sum(abs(ring.J_r).^2 + abs(ring.J_theta).^2 + ...
    abs(ring.J_phi).^2, 1).';
if isfield(ring,'precise_energy'), energy=ring.precise_energy; end
total_energy = sum(energy);
if isfield(expansion, 'max_abs_m') && ~isempty(expansion.max_abs_m)
    selected = abs(all_m) <= expansion.max_abs_m;
    if max(abs(all_m)) < expansion.max_abs_m
        error('swe_from_currents:AzimuthalNyquist', ...
            'The current grid cannot resolve max_abs_m=%d.', ...
            expansion.max_abs_m);
    end
    threshold = NaN;
    selection_source = 'explicit_m_range';
elseif strcmp(policy, 'adaptive') && relative_tolerance > 0 && ...
        total_energy > 0
    threshold = relative_tolerance*max(energy);
    selected = energy > threshold;
    if ~any(selected)
        [~, strongest] = max(energy);
        selected(strongest) = true;
    end
    selection_source = 'measured_complete_current_fft';
elseif strcmp(policy, 'all') || (strcmp(policy,'adaptive') && (total_energy==0 || relative_tolerance<=0))
    selected = true(size(energy));
    threshold = 0;
    selection_source = 'complete_resolved_m_range';
else
    error('swe_from_currents:ModePolicy', ...
        'mode_policy must be all or adaptive.');
end
active_m = all_m(selected).';
discarded_energy = sum(energy(~selected));
detail = struct( ...
    'policy', policy, ...
    'relative_energy_tolerance', relative_tolerance, ...
    'absolute_energy_threshold', threshold, ...
    'discarded_current_spectrum_energy_ratio', ...
        discarded_energy/max(total_energy, realmin), ...
    'selection_source', selection_source);
if isfield(ring,'precise_energy')
    detail.selection_source='precision_current_spectrum';
end
end

function [j, j2] = regular_radial(N, x)
if any(~isfinite(x(:))) || any(x(:) <= 0)
    error('swe_from_currents:OriginOnSource', ...
        'The expansion center must not coincide with a source point.');
end
[j, j2] = drd_swe_current.core.high_order_spherical_radial('j', 1:N, x);
if any(~isfinite(j(:))) || any(~isfinite(j2(:)))
    error('swe_from_currents:RegularRadial', ...
        'Regular spherical Bessel evaluation produced non-finite values.');
end
end

function validate_radial_block(j, j2, ring_count, N)
expected = [ring_count, N];
if ~isnumeric(j) || ~isnumeric(j2) || ...
        ~isequal(size(j), expected) || ~isequal(size(j2), expected) || ...
        ~isreal(j) || ~isreal(j2) || ...
        any(~isfinite(j(:))) || any(~isfinite(j2(:)))
    error('swe_from_currents:RadialBackendOutput', ...
        ['The radial backend must return two finite real ', ...
         '%d-by-%d arrays.'], ring_count, N);
end
end

function name = radial_backend_name(options, has_radial_backend)
if has_radial_backend
    name = text_option(options, 'swe_radial_backend', ...
        'provided_function');
else
    name = 'mcode_high_order';
end
end

function name = projection_backend_name(options, has_projector)
if has_projector
    name = text_option(options, 'swe_projector_backend', ...
        'provided_function');
else
    name = 'mcode_serial';
end
end

function [Q1, Q2] = project_serial( ...
        N, phys, ring, mode_columns, active_m, radial, radial_two)
mode_count = numel(active_m);
Q1 = complex(zeros(mode_count, N));
Q2 = complex(zeros(mode_count, N));
alpha = drd_swe_current.core.swe_from_currents_alpha(N);
[P, D, V] = drd_swe_current.core.high_order_associated_legendre(active_m, 1:N, ring.theta);
scale = -phys.k*sqrt(phys.eta_0_imp);

for mode_index = 1:mode_count
    m = active_m(mode_index);
    basis_row = mode_index;
    alpha_row = m + N + 1;
    spectrum_column = mode_columns(mode_index);
    current_r = ring.J_r(:, spectrum_column);
    current_theta = ring.J_theta(:, spectrum_column);
    current_phi = ring.J_phi(:, spectrum_column);
    for n = max(1, abs(m)):N
        p = reshape(P(basis_row, n, :), ring.count, 1);
        d = reshape(D(basis_row, n, :), ring.count, 1);
        v = reshape(V(basis_row, n, :), ring.count, 1);
        radial_n = radial(:, n);
        radial_two_n = radial_two(:, n);
        beta_radial = n*(n + 1)*radial_n./ring.kr;
        sum_one = sum(radial_n.*( ...
            -1i*v.*current_theta - d.*current_phi));
        sum_two = sum(beta_radial.*p.*current_r + ...
            radial_two_n.*(d.*current_theta - ...
            1i*v.*current_phi));
        Q1(mode_index, n) = ...
            scale*alpha(alpha_row, n)*sum_one;
        Q2(mode_index, n) = ...
            scale*alpha(alpha_row, n)*sum_two;
    end
end
end

function block_size = radial_block_size(options, N, mode_count, ring_count)
requested = numeric_option(options, 'radial_block_size', 0);
if requested > 0
    block_size = min(ring_count, max(1, floor(requested)));
    return;
end
target_bytes = numeric_option(options, ...
    'radial_block_target_bytes', 384 .* 1024.^2);
bytes_per_ring = max(1, 8 .* N .* (2 + 3 .* mode_count));
block_size = min([ring_count, 2048, ...
    max(1, floor(target_bytes ./ bytes_per_ring))]);
end

function part = slice_ring(ring, indices)
part = ring;
names = fieldnames(ring);
for index = 1:numel(names)
    name = names{index};
    value = ring.(name);
    if (isnumeric(value) || islogical(value)) && ...
            ~isscalar(value) && size(value, 1) == ring.count
        part.(name) = value(indices, :);
    end
end
part.count = numel(indices);
end

function [sum_value, compensation] = compensated_add( ...
        sum_value, compensation, increment)
adjusted = increment - compensation;
updated = sum_value + adjusted;
compensation = (updated - sum_value) - adjusted;
sum_value = updated;
end

function value = text_option(options, name, default_value)
value = default_value;
if isfield(options, name) && ~isempty(options.(name))
    value = options.(name);
end
value = lower(strtrim(char(value)));
end

function value = numeric_option(options, name, default_value)
value = default_value;
if isfield(options, name) && ~isempty(options.(name))
    value = double(options.(name));
end
if ~isscalar(value) || ~isreal(value) || ~isfinite(value) || value < 0
    error('swe_from_currents:Option', ...
        'options.%s must be a nonnegative finite scalar.', name);
end
end

function value = logical_option(options, name, default_value)
value = default_value;
if isfield(options, name) && ~isempty(options.(name))
    value = options.(name);
end
if ~(isscalar(value) && (islogical(value) || isnumeric(value)))
    error('swe_from_currents:Option', ...
        'options.%s must be a logical scalar.', name);
end
value = logical(value);
end

function value = explicit_max_abs_m(expansion)
value = [];
if isfield(expansion, 'max_abs_m') && ~isempty(expansion.max_abs_m)
    value = expansion.max_abs_m;
end
end
