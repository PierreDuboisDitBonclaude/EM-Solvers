function [Q, info] = imported_swe_analysis_core( ...
        field, requested_N, radius_m, phys, domain, options)
%IMPORTED_SWE_ANALYSIS_CORE Analyze complete spherical fields into Hansen Q.
% Exact Gauss-Legendre and Clenshaw-Curtis theta rules are accepted. Phi
% must be a complete cyclic uniform grid. No interpolation is performed.

if nargin < 6 || isempty(options), options = struct(); end
field = drd_import.core.imported_swe_field_payload('normalize', field);
if ~isfield(options,'precision_backend_function')
    for name = {'E_r','E_theta','E_phi','H_r','H_theta','H_phi'}
        key = [name{1} '_precision_components'];
        if ~isfield(field,key), continue; end
        p = field.(key);
        preview = field.(name{1});
        lost = (~isfinite(real(preview)) | ~isfinite(imag(preview))) | ...
            ((real(preview) == 0) & any(p.real_components ~= 0,3)) | ...
            ((imag(preview) == 0) & any(p.imag_components ~= 0,3));
        if p.component_count > 1 || any(lost(:))
            error('imported_swe:FieldPrecisionLoss','FP64 compatibility cannot consume this field payload; select a high-precision mode.');
        end
    end
end
if isfield(options,'precision_backend_function')
    field = drd_import.core.imported_swe_real_input('normalize',field, ...
        {'theta_rad','theta_deg','phi_rad','phi_deg'},drd_import.core.imported_swe_field_payload('layout',options));
    if isfield(field,'grid')
        field.grid = drd_import.core.imported_swe_real_input('normalize',field.grid, ...
            {'theta','phi','theta_rad','phi_rad'},drd_import.core.imported_swe_field_payload('layout',options));
    end
end
[grid, field, grid_info] = analysis_grid(field, requested_N, options);
backend = analysis_backend(options);
if strcmp(domain, 'nearfield')
    field = validate_near_field(field, grid);
    if isfield(options, 'precision_backend_function') && ...
            ~isempty(options.precision_backend_function)
        radial = [];
        radial_two = [];
        radial_info = struct('algorithm', ...
            'integrated_multiprecision_backend');
    else
        [radial, radial_two, radial_info] = outgoing_radial( ...
            phys.k*radius_m, grid.N, backend);
    end
    beta = (1:grid.N).*((1:grid.N) + 1)/(phys.k*radius_m);
    if ~isfield(options,'precision_backend_function') && isfield(field,'E_theta')
        [Q, backend_info] = analyze_electric_backend(field, grid, radial, ...
            radial_two, beta, radius_m, phys, backend, options);
        [Q_precision, backend_info] = take_precision_payload(backend_info);
    else
        [Q, Q_precision, backend_info] = analyze_near_pair(field, grid, radial, ...
            radial_two, beta, radius_m, phys, backend, options);
    end
    if ~isempty(Q_precision), Q = precision_payload_to_dense(Q_precision); end
    info = struct('backend', backend_info.backend, ...
        'domain', 'nearfield', ...
        'grid_point_count', grid.ps*grid.ts, ...
        'radial_family', 'outgoing_spherical_hankel_h1', ...
        'radial_high_order', radial_info, ...
        'execution', backend_info);
    if ~isempty(Q_precision), info.Q_precision = Q_precision; end
elseif strcmp(domain, 'farfield')
    field = validate_far_field(field, grid);
    [radial, radial_two] = farfield_radial(grid.N);
    beta = zeros(1, grid.N);
    has_electric = isfield(field, 'E_theta') && isfield(field, 'E_phi');
    has_magnetic = isfield(field, 'H_theta') && isfield(field, 'H_phi');
    if ~has_electric && ~has_magnetic
        error('imported_swe:FarfieldComponents', ...
            'Far-field input requires an E or H tangential component pair.');
    end
    if has_electric
        electric = struct('E_r', complex(zeros(grid.ps, grid.ts)), ...
            'E_theta', field.E_theta, 'E_phi', field.E_phi);
        electric = copy_field_payloads(electric, field, 'E');
        [Q_electric, electric_info] = analyze_electric_backend(electric, ...
            grid, radial, radial_two, beta, Inf, phys, backend, options);
        [Q_electric_precision, electric_info] = ...
            take_precision_payload(electric_info);
    else
        Q_electric = [];
        Q_electric_precision = [];
        electric_info = struct('backend', backend);
    end
    if has_magnetic
        equivalent = struct('E_r', complex(zeros(grid.ps, grid.ts)), ...
            'E_theta', 1i*field.H_theta/phys.eta_0_admit, ...
            'E_phi', 1i*field.H_phi/phys.eta_0_admit);
        if isfield(options, 'precision_backend_function')
            equivalent = copy_field_payloads(equivalent, field, 'H');
            equivalent.precision_magnetic = true;
            equivalent.E_theta = field.H_theta;
            equivalent.E_phi = field.H_phi;
        end
        [Q_swapped, magnetic_info] = analyze_electric_backend(equivalent, ...
            grid, radial, radial_two, beta, Inf, phys, backend, options);
        Q_magnetic = flip(Q_swapped, 1);
        [Q_magnetic_precision, magnetic_info] = ...
            take_precision_payload(magnetic_info);
        if ~isempty(Q_magnetic_precision)
            Q_magnetic_precision = swap_precision_families( ...
                Q_magnetic_precision);
        end
    else
        Q_magnetic = [];
        Q_magnetic_precision = [];
        magnetic_info = struct('backend', backend);
    end
    if has_electric && has_magnetic
        Q_precision = average_precision_payloads( ...
            Q_electric_precision, Q_magnetic_precision);
        if isempty(Q_precision)
            Q = 0.5*(Q_electric + Q_magnetic);
        else
            Q = precision_payload_to_dense(Q_precision);
        end
        consistency = norm(Q_electric(:) - Q_magnetic(:))/ ...
            max(norm(Q(:)), realmin);
        combination = 'equal_weight_E_H';
        backend_info = electric_info;
        backend_info.magnetic_execution = magnetic_info;
    elseif has_electric
        Q = Q_electric;
        Q_precision = Q_electric_precision;
        if ~isempty(Q_precision), Q = precision_payload_to_dense(Q_precision); end
        consistency = NaN;
        combination = 'electric_only';
        backend_info = electric_info;
    else
        Q = Q_magnetic;
        Q_precision = Q_magnetic_precision;
        if ~isempty(Q_precision), Q = precision_payload_to_dense(Q_precision); end
        consistency = NaN;
        combination = 'magnetic_only';
        backend_info = magnetic_info;
    end
    info = struct('backend', backend_info.backend, ...
        'domain', 'farfield_pattern', ...
        'grid_point_count', grid.ps*grid.ts, ...
        'combination', combination, ...
        'electric_magnetic_relative_Q_difference', consistency, ...
        'normalization', 'sqrt(4*pi)*limit(kr*exp(-i*kr)*field)', ...
        'radial_family', 'hansen_farfield_limit', ...
        'execution', backend_info);
    if ~isempty(Q_precision), info.Q_precision = Q_precision; end
else
    error('imported_swe:AnalysisDomain', ...
        'domain must be nearfield or farfield.');
end
if ~isempty(Q_precision) && strcmp(Q_precision.precision,'fp64_scaled') && ...
        option_value(options,'return_scaled_output',false)
    info.execution.Q_mantissa_exponent = legacy_scaled_q(Q_precision,grid.N);
end
info.N = grid.N;
info.theta_sampling = grid.name;
info.phi_sampling = 'full_uniform';
info.interpolation_used = false;
info.grid = grid_info;
info.poles = validate_poles(field, grid, option_value( ...
    options, 'pole_relative_tolerance', 1e-8));
info.nyquist = validate_nyquist(field, grid, option_value( ...
    options, 'nyquist_relative_tolerance', 1e-8));
info.resolved_modes = struct('maximum_n', grid.N, ...
    'maximum_absolute_m', grid.maximum_m, ...
    'm_values', grid.active_m(:).');
end

function output = legacy_scaled_q(payload,N)
output = struct('format','HANSEN_Q_BASE2_SCALED_COMPLEX_FP64');
rows = double(payload.m_values) + N + 1;
for index = 1:2
    name = sprintf('Q%d',index);
    p = payload.(name);
    r = double(p.real_limb); i = double(p.imag_limb);
    re = double(p.real_exponent2); ie = double(p.imag_exponent2);
    exponent = max(re,ie);
    exponent(r == 0) = ie(r == 0);
    exponent(i == 0) = re(i == 0);
    mantissa = complex(pow2(r,re-exponent),pow2(i,ie-exponent));
    [~,shift] = log2(max(abs(real(mantissa)),abs(imag(mantissa))));
    mantissa = complex(pow2(real(mantissa),-shift),pow2(imag(mantissa),-shift));
    exponent = exponent + shift;
    exponent(mantissa == 0) = 0;
    value = struct('mantissa',complex(zeros(2*N+1,N)),'exponent2',zeros(2*N+1,N));
    value.mantissa(rows,:) = mantissa;
    value.exponent2(rows,:) = exponent;
    output.(name) = value;
end
end

function [Q, payload, detail] = analyze_near_pair(field, grid, radial, ...
        radial_two, beta, radius, phys, backend, options)
has_e = isfield(field,'E_theta');
has_h = isfield(field,'H_theta');
qe = []; pe = []; de = struct(); qh = []; ph = []; dh = struct();
if has_e
    [qe,de] = analyze_electric_backend(field,grid,radial,radial_two,beta,radius,phys,backend,options);
    [pe,de] = take_precision_payload(de);
end
if has_h
    equivalent = struct('E_r',field.H_r,'E_theta',field.H_theta,'E_phi',field.H_phi);
    equivalent = copy_field_payloads(equivalent,field,'H');
    if isfield(options,'precision_backend_function')
        equivalent.precision_magnetic = true;
    else
        for name = {'E_r','E_theta','E_phi'}
            equivalent.(name{1}) = 1i*equivalent.(name{1})/phys.eta_0_admit;
        end
    end
    [qh,dh] = analyze_electric_backend(equivalent,grid,radial,radial_two,beta,radius,phys,backend,options);
    qh = flip(qh,1);
    [ph,dh] = take_precision_payload(dh);
    if ~isempty(ph), ph = swap_precision_families(ph); end
end
if has_e && has_h
    Q = 0.5*(qe+qh); payload = average_precision_payloads(pe,ph);
    detail = de; detail.magnetic_execution = dh;
elseif has_e
    Q = qe; payload = pe; detail = de;
else
    Q = qh; payload = ph; detail = dh;
end
end

function output = copy_field_payloads(output, input, prefix)
for suffix = {'r','theta','phi'}
    source = [prefix '_' suffix{1} '_precision_components'];
    destination = ['E_' suffix{1} '_precision_components'];
    if isfield(input, source), output.(destination) = input.(source); end
end
if isfield(input,'precision_sampling'), output.precision_sampling = input.precision_sampling; end
for key = {'precision_cut_basis','precision_theta_ramp'}
    if isfield(input,key{1}), output.(key{1}) = input.(key{1}); end
end
if isfield(input, 'precision_radius_normalization')
    output.precision_radius_normalization = input.precision_radius_normalization;
end
end

function [payload, detail] = take_precision_payload(detail)
payload = [];
if isstruct(detail) && isfield(detail, 'Q_precision') && ...
        ~isempty(detail.Q_precision)
    payload = detail.Q_precision;
    detail = rmfield(detail, 'Q_precision');
end
end

function payload = swap_precision_families(payload)
temporary = payload.Q1;
payload.Q1 = payload.Q2;
payload.Q2 = temporary;
end

function output = average_precision_payloads(first, second)
output = [];
if isempty(first) || isempty(second)
    return;
end
identity = {'format_id', 'precision', 'precision_bits', ...
    'component_count', 'order_N', 'm_values', 'coefficient_convention'};
for index = 1:numel(identity)
    name = identity{index};
    if ~isfield(first, name) || ~isfield(second, name) || ...
            ~isequal(first.(name), second.(name))
        error('imported_swe:PrecisionCombination', ...
            'Electric and magnetic Q precision payloads are incompatible.');
    end
end
output = first;
for family = {'Q1', 'Q2'}
    family_name = family{1};
    for component = {'real', 'imag'}
        component_name = component{1};
        limb_name = [component_name, '_limb'];
        exponent_name = [component_name, '_exponent2'];
        [limbs, exponents] = average_scaled_arrays( ...
            first.(family_name).(limb_name), ...
            first.(family_name).(exponent_name), ...
            second.(family_name).(limb_name), ...
            second.(family_name).(exponent_name), double(first.component_count));
        output.(family_name).(limb_name) = limbs;
        output.(family_name).(exponent_name) = exponents;
    end
end
end

function [output_limb, output_exponent] = average_scaled_arrays( ...
        first_limb, first_exponent, second_limb, second_exponent, component_count)
shape = size(first_limb);
if ~isequal(size(first_exponent), shape) || ...
        ~isequal(size(second_limb), shape) || ...
        ~isequal(size(second_exponent), shape)
    error('imported_swe:PrecisionCombination', ...
        'Precision component arrays have incompatible dimensions.');
end
value_count = numel(first_limb)/component_count;
first_limb = reshape(first_limb, value_count, component_count);
first_exponent = reshape(first_exponent, value_count, component_count);
second_limb = reshape(second_limb, value_count, component_count);
second_exponent = reshape(second_exponent, value_count, component_count);
output_limb = zeros(value_count, component_count);
output_exponent = zeros(value_count, component_count, 'int64');
for value_index = 1:value_count
    terms_limb = [first_limb(value_index, :), ...
        second_limb(value_index, :)];
    terms_exponent = [first_exponent(value_index, :), ...
        second_exponent(value_index, :)] - int64(1);
    [output_limb(value_index, :), output_exponent(value_index, :)] = ...
        compress_scaled_terms(terms_limb, terms_exponent, component_count);
end
output_limb = reshape(output_limb, shape);
output_exponent = reshape(output_exponent, shape);
end

function [limbs, exponents] = compress_scaled_terms( ...
        term_limb, term_exponent, component_count)
active = term_limb ~= 0;
term_limb = term_limb(active);
term_exponent = term_exponent(active);
limbs = zeros(1, component_count);
exponents = zeros(1, component_count, 'int64');
if isempty(term_limb), return; end
magnitude = double(term_exponent) + log2(abs(term_limb));
[~, order] = sort(magnitude, 'descend');
term_limb = term_limb(order);
term_exponent = term_exponent(order);
for term_index = 1:numel(term_limb)
    residual_limb = term_limb(term_index);
    residual_exponent = term_exponent(term_index);
    for component = 1:component_count
        if residual_limb == 0, break; end
        if limbs(component) == 0
            limbs(component) = residual_limb;
            exponents(component) = residual_exponent;
            residual_limb = 0;
            break;
        end
        [limbs(component), exponents(component), ...
            residual_limb, residual_exponent] = scaled_two_sum( ...
                limbs(component), exponents(component), ...
                residual_limb, residual_exponent);
    end
end
end

function [high_limb, high_exponent, low_limb, low_exponent] = ...
        scaled_two_sum(first_limb, first_exponent, second_limb, second_exponent)
first_magnitude = double(first_exponent) + log2(abs(first_limb));
second_magnitude = double(second_exponent) + log2(abs(second_limb));
if second_magnitude > first_magnitude
    [first_limb, second_limb] = deal(second_limb, first_limb);
    [first_exponent, second_exponent] = ...
        deal(second_exponent, first_exponent);
end
gap = double(first_exponent - second_exponent);
if gap > 1070
    high_limb = first_limb;
    high_exponent = first_exponent;
    low_limb = second_limb;
    low_exponent = second_exponent;
    return;
end
second_aligned = pow2(second_limb, -gap);
[sum_value, error_value] = two_sum(first_limb, second_aligned);
[high_limb, high_exponent] = normalize_scaled( ...
    sum_value, first_exponent);
[low_limb, low_exponent] = normalize_scaled( ...
    error_value, first_exponent);
end

function [sum_value, error_value] = two_sum(first, second)
sum_value = first + second;
second_virtual = sum_value - first;
first_virtual = sum_value - second_virtual;
error_value = (first - first_virtual) + (second - second_virtual);
end

function [limb, exponent] = normalize_scaled(limb, exponent)
if limb == 0
    exponent = int64(0);
    return;
end
[limb, shift] = log2(limb);
exponent = exponent + int64(shift);
end

function Q = precision_payload_to_dense(payload)
N = double(payload.order_N);
rows = double(payload.m_values) + N + 1;
Q = complex(zeros(2, 2*N + 1, N));
for family_index = 1:2
    family = payload.(sprintf('Q%d', family_index));
    real_value = sum(family.real_limb .* ...
        pow2(double(family.real_exponent2)), 3);
    imag_value = sum(family.imag_limb .* ...
        pow2(double(family.imag_exponent2)), 3);
    Q(family_index, rows, :) = reshape( ...
        real_value + 1i .* imag_value, 1, numel(rows), N);
end
end

function [Q, detail] = analyze_electric_backend( ...
        field, grid, radial, radial_two, beta, radius_m, phys, backend, options)
if isfield(options, 'precision_backend_function') && ...
        ~isempty(options.precision_backend_function)
    if ~isa(options.precision_backend_function, 'function_handle')
        error('imported_swe:PrecisionBackendFunction', ...
            'options.precision_backend_function must be a function handle.');
    end
    [Q, detail] = options.precision_backend_function( ...
        field, grid, radius_m, phys, options);
    if ~isstruct(detail), detail = struct(); end
    detail.backend = backend;
    return;
end
[C_r, C_theta, C_phi] = spectral_components(field, grid);
if strcmp(backend, 'serial_mcode')
    started = tic;
    Q = analyze_electric_serial(C_r, C_theta, C_phi, grid, radial, ...
        radial_two, beta, radius_m, phys);
    detail = struct('backend', 'serial_mcode', ...
        'implementation', 'mcode_high_order_projection', ...
        'precision', 'fp64', 'elapsed_seconds', toc(started), ...
        'interpolation_used', false, ...
        'radial_source', 'mandatory_high_order_mcode_radial');
    return;
end
backend_function = [];
if isfield(options, 'backend_function') && ~isempty(options.backend_function)
    backend_function = options.backend_function;
else
    backend_function = packaged_backend(backend);
end
if isempty(backend_function) || ~isa(backend_function, 'function_handle')
    error('imported_swe:BackendUnavailable', ...
        'The requested analysis backend %s is not available.', backend);
end
[Q, detail] = backend_function(C_r, C_theta, C_phi, grid, radial, ...
    radial_two, beta, radius_m, phys, backend, options);
if ~isstruct(detail), detail = struct(); end
detail.backend = backend;
end

function Q = analyze_electric_serial(C_r, C_theta, C_phi, grid, ...
        radial, radial_two, beta, radius_m, phys)
N = grid.N;
M = grid.M;
alpha = drd_import.core.imported_swe_alpha(N);
alpha_radial = bsxfun(@times, alpha, radial);
alpha_beta_radial = bsxfun(@times, alpha_radial, beta);
alpha_radial_two = bsxfun(@times, alpha, radial_two);
[P, D, V] = drd_import.core.imported_swe_angular_basis(N, grid.theta);
C_r = reshape(C_r, M, 1, grid.ts);
C_theta = reshape(C_theta, M, 1, grid.ts);
C_phi = reshape(C_phi, M, 1, grid.ts);
radial_projection = sum(bsxfun(@times, P, C_r), 3);
d_phi_projection = sum(bsxfun(@times, D, C_phi), 3);
m_theta_projection = sum(bsxfun(@times, V, C_theta), 3);
d_theta_projection = sum(bsxfun(@times, D, C_theta), 3);
m_phi_projection = sum(bsxfun(@times, V, C_phi), 3);
S1 = alpha_radial.*(1i*m_theta_projection - d_phi_projection);
S2 = alpha_beta_radial.*radial_projection + ...
    alpha_radial_two.*(d_theta_projection + 1i*m_phi_projection);
Q = finish_projection(S1, S2, radial, radial_two, radius_m, phys, N);
end

function Q = finish_projection( ...
        S1, S2, radial, radial_two, radius_m, phys, N)
M = 2*N + 1;
m = (-N:N).';
integration_factor = sqrt(phys.eta_0_admit)/phys.k*(-1).^m;
I1 = bsxfun(@times, flipud(S1), integration_factor);
I2 = bsxfun(@times, flipud(S2), integration_factor);
n = (1:N).';
denominator_1 = radial(:).^2;
if isinf(radius_m)
    denominator_2 = radial_two(:).^2;
else
    denominator_2 = radial_two(:).^2 + ...
        n.*(n + 1).*radial(:).^2/(phys.k*radius_m)^2;
end
Q = complex(zeros(2, M, N));
Q(1, :, :) = reshape(bsxfun(@rdivide, I1, denominator_1.'), 1, M, N);
Q(2, :, :) = reshape(bsxfun(@rdivide, I2, denominator_2.'), 1, M, N);
end

function [C_r, C_theta, C_phi] = spectral_components(field, grid)
M = grid.M;
C_r = complex(zeros(M, grid.ts));
C_theta = complex(zeros(M, grid.ts));
C_phi = complex(zeros(M, grid.ts));
rows = grid.active_m + grid.N + 1;
if grid.legacy_fft
    C_r = fftshift(2*pi*ifft(field.E_r, [], 1), 1);
    C_theta = fftshift(2*pi*ifft(field.E_theta, [], 1), 1);
    C_phi = fftshift(2*pi*ifft(field.E_phi, [], 1), 1);
else
    phase = exp(1i*grid.active_m(:)*grid.phi(:).');
    C_r(rows, :) = grid.dphi*phase*field.E_r;
    C_theta(rows, :) = grid.dphi*phase*field.E_theta;
    C_phi(rows, :) = grid.dphi*phase*field.E_phi;
end
C_r = bsxfun(@times, C_r, grid.wmu.');
C_theta = bsxfun(@times, C_theta, grid.wmu.');
C_phi = bsxfun(@times, C_phi, grid.wmu.');
end

function [grid, field, info] = analysis_grid(field, requested_N, options)
[has_coordinates, theta, phi] = explicit_coordinates(field);
if ~has_coordinates
    if isempty(requested_N)
        error('imported_swe:SampleOrder', ...
            'Legacy sampled fields require an explicit or inferable order N.');
    end
    N = requested_N;
    [mu, weights] = drd_import.core.high_order_gauss_legendre(N + 1, -1, 1);
    grid = base_grid(N, acos(mu(:)), weights(:), ...
        (0:2*N).'*2*pi/(2*N + 1), 'gauss_legendre');
    grid.legacy_fft = true;
    grid.precision_sampling(1:2) = [2,2];
    field.precision_sampling = grid.precision_sampling;
    field = reorder_field(field, 1:grid.ps, 1:grid.ts);
    info = grid_report(grid, 'implicit_historical_grid');
    return;
end

[theta, theta_order] = sort(double(theta(:)), 'ascend');
theta_tolerance = max(256*eps*max(1, numel(theta)), 2e-12);
if theta(1) < -theta_tolerance || theta(end) > pi + theta_tolerance
    error('imported_swe:ThetaRange', 'Theta must lie in [0,pi].');
end
requested_sampling = option_text(options, 'theta_sampling', 'auto');
[gl_match, gl_weights] = match_gauss_legendre(theta, theta_tolerance);
[cc_match, cc_weights] = match_clenshaw_curtis(theta, theta_tolerance);
if strcmp(requested_sampling, 'auto')
    if gl_match
        sampling = 'gauss_legendre'; weights = gl_weights;
    elseif cc_match
        sampling = 'clenshaw_curtis'; weights = cc_weights;
    else
        error('imported_swe:ThetaSampling', ...
            ['Theta is neither Gauss-Legendre nor equidistant ', ...
             'Clenshaw-Curtis sampling including both poles.']);
    end
elseif strcmp(requested_sampling, 'gauss_legendre')
    if ~gl_match
        error('imported_swe:ThetaSampling', ...
            'The supplied theta nodes are not Gauss-Legendre nodes.');
    end
    sampling = requested_sampling; weights = gl_weights;
elseif strcmp(requested_sampling, 'clenshaw_curtis')
    if ~cc_match
        error('imported_swe:ThetaSampling', ...
            ['Clenshaw-Curtis requires equidistant theta nodes from ', ...
             'zero through pi, including both poles.']);
    end
    sampling = requested_sampling; weights = cc_weights;
else
    error('imported_swe:ThetaSampling', ...
        'theta_sampling must be auto, gauss_legendre or clenshaw_curtis.');
end
if strcmp(sampling, 'gauss_legendre')
    maximum_N = numel(theta) - 1;
else
    maximum_N = floor((numel(theta) - 2)/2);
end
if isempty(requested_N), N = maximum_N; else, N = requested_N; end
if N > maximum_N || N < 1 || N ~= round(N)
    error('imported_swe:ThetaOrder', ...
        'Order N=%d is unsupported by the supplied %s theta grid.', ...
        N, sampling);
end

phi_input = double(phi(:));
phi = mod(phi_input, 2*pi);
[phi, phi_order] = sort(phi, 'ascend');
validate_phi(phi);
grid = base_grid(N, theta, weights, phi, sampling);
grid.legacy_fft = false;
grid.precision_phi = phi_input(phi_order);
if isfield(field,'precision_theta_degrees')
    grid.precision_theta = double(field.precision_theta_degrees(theta_order));
    grid.precision_sampling(1) = 1;
elseif ~isfield(field,'theta_rad') && isfield(field,'theta_deg')
    grid.precision_theta = double(field.theta_deg(theta_order));
    grid.precision_sampling(1) = 1;
end
if isfield(field,'precision_phi_degrees')
    grid.precision_phi = double(field.precision_phi_degrees(phi_order));
    grid.precision_sampling(2) = 1;
elseif ~isfield(field,'phi_rad') && isfield(field,'phi_deg')
    grid.precision_phi = double(field.phi_deg(phi_order));
    grid.precision_sampling(2) = 1;
elseif isfield(field,'precision_phi_generated')
    grid.precision_sampling(2) = 2;
end
if isfield(field,'precision_reconstruction')
    grid.precision_sampling(4:5) = field.precision_reconstruction;
end
if isfield(field,'precision_cut_basis')
    field.precision_cut_basis = field.precision_cut_basis(phi_order,:);
    grid.precision_sampling(6) = 1;
end
if isfield(field,'precision_theta_ramp')
    grid.precision_theta = field.precision_theta_indices(theta_order);
    grid.precision_sampling(1) = 3;
end
if isfield(options,'precision_backend_function')
    grid = retain_sampling_payload(grid,field,'theta',theta_order);
    grid = retain_sampling_payload(grid,field,'phi',phi_order);
end
field.precision_sampling = grid.precision_sampling;
field = reorder_field(field, phi_order, theta_order);
info = grid_report(grid, 'explicit_full_sphere_grid');
end

function grid = retain_sampling_payload(grid,field,name,order)
if grid.precision_sampling(1+strcmp(name,'phi')) >= 2 || ...
        isfield(field,['precision_' name '_degrees']), return; end
unit = 0;
rad = [name '_rad']; deg = [name '_deg'];
p = drd_import.core.imported_swe_real_input('get',field,rad);
if isempty(p)
    p = drd_import.core.imported_swe_real_input('get',field,deg); unit = 1;
end
if isempty(p) && isfield(field,'grid')
    p = drd_import.core.imported_swe_real_input('get',field.grid,rad); unit = 0;
    if isempty(p), p = drd_import.core.imported_swe_real_input('get',field.grid,name); end
end
if isempty(p), return; end
L = p.component_count;
for key = {'real_components','imag_components','real_exponent2','imag_exponent2'}
    v = reshape(p.(key{1}),[],1,L);
    p.(key{1}) = v(order,1,:);
end
grid.(['precision_' name '_payload']) = p;
axis = 1 + strcmp(name,'phi');
% CUT ramps/generated grids already carry an exact selected-arithmetic recipe.
if grid.precision_sampling(axis)<2, grid.precision_sampling(axis)=unit; end
end

function grid = base_grid(N, theta, weights, phi, name)
phi_count = numel(phi);
if mod(phi_count, 2) == 0
    maximum_m_available = phi_count/2 - 1;
    excluded = phi_count/2;
else
    maximum_m_available = (phi_count - 1)/2;
    excluded = [];
end
maximum_m = min(N, maximum_m_available);
grid = struct('N', N, 'M', 2*N + 1, 'ts', numel(theta), ...
    'ps', phi_count, 'theta', theta(:), 'mu', cos(theta(:)), ...
    'wmu', weights(:), 'phi', phi(:), 'dphi', 2*pi/phi_count, ...
    'name', name, 'active_m', (-maximum_m:maximum_m).', ...
    'maximum_m', maximum_m, 'excluded_nyquist_m', excluded, ...
    'legacy_fft', false, 'precision_theta',theta(:),'precision_phi',phi(:), ...
    'precision_sampling',[0,0,1+double(strcmp(name,'clenshaw_curtis')),0,0,0]);
end

function report = grid_report(grid, source)
report = struct('source', source, 'theta_sampling', grid.name, ...
    'theta_point_count', grid.ts, 'phi_point_count', grid.ps, ...
    'selected_order', grid.N, ...
    'maximum_unambiguous_m', grid.maximum_m, ...
    'active_m', grid.active_m(:).', ...
    'excluded_nyquist_m', grid.excluded_nyquist_m, ...
    'interpolation_used', false, 'full_sphere', true);
end

function [present, theta, phi] = explicit_coordinates(field)
theta = coordinate(field, 'theta');
phi = coordinate(field, 'phi');
present = ~isempty(theta) || ~isempty(phi);
if present && (isempty(theta) || isempty(phi))
    error('imported_swe:Coordinates', ...
        'Explicit full-sphere input requires both theta and phi coordinates.');
end
end

function value = coordinate(field, name)
value = [];
rad_name = [name, '_rad'];
deg_name = [name, '_deg'];
if isfield(field, rad_name), value = field.(rad_name);
elseif isfield(field, deg_name), value = double(field.(deg_name))*pi/180;
elseif isfield(field, 'grid') && isstruct(field.grid)
    if isfield(field.grid, rad_name), value = field.grid.(rad_name);
    elseif isfield(field.grid, name), value = field.grid.(name);
    end
end
end

function field = reorder_field(field, phi_order, theta_order)
names = {'E_r', 'E_theta', 'E_phi', 'H_r', 'H_theta', 'H_phi'};
expected = [numel(phi_order), numel(theta_order)];
for index = 1:numel(names)
    name = names{index};
    if ~isfield(field, name), continue; end
    value = field.(name);
    if ~isnumeric(value) || ~isequal(size(value), expected)
        error('imported_swe:SampledField', ...
            '%s must have size %d x %d (phi x theta).', ...
            name, expected(1), expected(2));
    end
    field.(name) = complex(double(value(phi_order, theta_order)));
    key = [name '_precision_components'];
    if isfield(field, key)
        field.(key) = drd_import.core.imported_swe_field_payload('reorder', field.(key), phi_order, theta_order);
    end
end
end

function [matches, weights] = match_gauss_legendre(theta, tolerance)
[mu, source_weights] = drd_import.core.high_order_gauss_legendre(numel(theta), -1, 1);
source_theta = acos(max(-1, min(1, mu(:))));
[expected, order] = sort(source_theta, 'ascend');
weights = source_weights(order);
matches = max(abs(theta - expected)) <= tolerance;
end

function [matches, weights] = match_clenshaw_curtis(theta, tolerance)
expected = linspace(0, pi, numel(theta)).';
weights = clenshaw_curtis_weights(numel(theta));
matches = max(abs(theta - expected)) <= tolerance;
end

function weights = clenshaw_curtis_weights(point_count)
interval_count = point_count - 1;
theta = pi*(0:interval_count)'/interval_count;
weights = zeros(point_count, 1);
interior = 2:interval_count;
v = ones(interval_count - 1, 1);
if mod(interval_count, 2) == 0
    weights(1) = 1/(interval_count^2 - 1);
    weights(end) = weights(1);
    for k = 1:(interval_count/2 - 1)
        v = v - 2*cos(2*k*theta(interior))/(4*k^2 - 1);
    end
    v = v - cos(interval_count*theta(interior))/(interval_count^2 - 1);
else
    weights(1) = 1/interval_count^2;
    weights(end) = weights(1);
    for k = 1:((interval_count - 1)/2)
        v = v - 2*cos(2*k*theta(interior))/(4*k^2 - 1);
    end
end
weights(interior) = 2*v/interval_count;
end

function validate_phi(phi)
if numel(phi) < 3
    error('imported_swe:PhiSampling', ...
        'A complete sphere requires at least three phi samples.');
end
tolerance = max(1024*eps*max(1, numel(phi)), 1e-11);
if any(diff(phi) <= tolerance)
    error('imported_swe:PhiSampling', ...
        'Phi contains duplicate samples, including a repeated 0/2*pi endpoint.');
end
step = 2*pi/numel(phi);
cyclic = diff([phi; phi(1) + 2*pi]);
if max(abs(cyclic - step)) > max(tolerance, 1e-10*step)
    error('imported_swe:PhiSampling', ...
        'Phi must cover the full azimuth with uniform cyclic spacing.');
end
end

function field = validate_near_field(field, grid)
required = {};
for prefix = {'E','H'}
    names = {[prefix{1} '_r'],[prefix{1} '_theta'],[prefix{1} '_phi']};
    if any(isfield(field,names))
        if ~all(isfield(field,names))
            error('imported_swe:SampledField','Near-field input requires complete E or H triples.');
        end
        required = [required,names]; %#ok<AGROW>
    end
end
if isempty(required), error('imported_swe:SampledField','Near-field components are missing.'); end
field = validate_components(field, grid, required, 'SampledField');
end

function field = validate_far_field(field, grid)
pairs = {'E_theta', 'E_phi'; 'H_theta', 'H_phi'};
required = {};
for pair = 1:size(pairs, 1)
    present = isfield(field, pairs{pair, 1}) || isfield(field, pairs{pair, 2});
    if present
        if ~(isfield(field, pairs{pair, 1}) && isfield(field, pairs{pair, 2}))
            error('imported_swe:Farfield', ...
                'Tangential E and H components must be supplied as pairs.');
        end
        required = [required, pairs(pair, :)]; %#ok<AGROW>
    end
end
field = validate_components(field, grid, required, 'Farfield');
end

function field = validate_components(field, grid, names, identifier)
for index = 1:numel(names)
    name = names{index};
    if ~isfield(field, name) || ...
            ~isequal(size(field.(name)), [grid.ps, grid.ts])
        error(['imported_swe:', identifier], ...
            '%s must have size %d x %d.', name, grid.ps, grid.ts);
    end
    value = complex(double(field.(name)));
    if ~isfield(field, [name '_precision_components']) && ...
            (any(~isfinite(real(value(:)))) || any(~isfinite(imag(value(:)))))
        error(['imported_swe:', identifier], ...
            '%s contains non-finite values.', name);
    end
    field.(name) = value;
end
end

function info = validate_poles(field, grid, tolerance)
info = struct('checked', false, 'relative_E', NaN, 'relative_H', NaN, ...
    'tolerance', tolerance);
if ~strcmp(grid.name, 'clenshaw_curtis'), return; end
if isfield(field,'precision_sampling') && field.precision_sampling(4) ~= 0
    info.canonicalized_in_selected_arithmetic = true;
    return;
end
info.checked = true;
if isfield(field,'precision_validation_preview')
    field = field.precision_validation_preview;
end
if isfield(field, 'E_theta')
    info.relative_E = pole_vector_error(field, 'E', grid);
end
if isfield(field, 'H_theta')
    info.relative_H = pole_vector_error(field, 'H', grid);
end
values = [info.relative_E, info.relative_H];
values = values(isfinite(values));
if any(values > tolerance)
    error('imported_swe:PoleConsistency', ...
        ['Samples at a pole do not describe a common Cartesian field ', ...
         'vector across phi (relative error %.3g).'], max(values));
end
end

function result = pole_vector_error(field, prefix, grid)
radial_name = [prefix, '_r'];
theta_name = [prefix, '_theta'];
phi_name = [prefix, '_phi'];
errors = zeros(2, 1);
for pole = 1:2
    t = 1 + (pole - 1)*(grid.ts - 1);
    theta = grid.theta(t);
    phi = grid.phi(:);
    er = [sin(theta)*cos(phi), sin(theta)*sin(phi), ...
        cos(theta)*ones(size(phi))];
    et = [cos(theta)*cos(phi), cos(theta)*sin(phi), ...
        -sin(theta)*ones(size(phi))];
    ep = [-sin(phi), cos(phi), zeros(size(phi))];
    theta_values = field.(theta_name);
    phi_values = field.(phi_name);
    vector = bsxfun(@times, theta_values(:, t), et) + ...
        bsxfun(@times, phi_values(:, t), ep);
    if isfield(field, radial_name)
        radial_values = field.(radial_name);
        vector = vector + bsxfun(@times, radial_values(:, t), er);
    end
    difference = bsxfun(@minus, vector, mean(vector, 1));
    errors(pole) = norm(difference(:))/max(norm(vector(:)), realmin);
end
result = max(errors);
end

function info = validate_nyquist(field, grid, tolerance)
info = struct('checked', false, 'relative_content', 0, ...
    'excluded_absolute_m', grid.excluded_nyquist_m, 'tolerance', tolerance);
if isempty(grid.excluded_nyquist_m) || grid.excluded_nyquist_m > grid.N
    return;
end
info.checked = true;
if isfield(field,'precision_validation_preview')
    field = field.precision_validation_preview;
end
names = {'E_r', 'E_theta', 'E_phi', 'H_r', 'H_theta', 'H_phi'};
nyquist = complex([]);
all_values = complex([]);
phase = exp(1i*grid.excluded_nyquist_m*grid.phi(:).');
for index = 1:numel(names)
    if isfield(field, names{index})
        value = field.(names{index});
        nyquist = [nyquist; (grid.dphi*phase*value).']; %#ok<AGROW>
        all_values = [all_values; value(:)]; %#ok<AGROW>
    end
end
info.relative_content = norm(nyquist(:))/ ...
    max(grid.dphi*sqrt(grid.ps)*norm(all_values(:)), realmin);
if info.relative_content > tolerance
    error('imported_swe:PhiNyquist', ...
        ['Even phi sampling cannot distinguish m=+%d from m=-%d; ', ...
         'ambiguous relative content is %.3g.'], ...
        grid.excluded_nyquist_m, grid.excluded_nyquist_m, ...
        info.relative_content);
end
end

function [radial, radial_two, diagnostics] = outgoing_radial( ...
        argument, N, backend)
if ~(isscalar(argument) && isreal(argument) && ...
        isfinite(argument) && argument > 0)
    error('imported_swe:SphereRadius', ...
        'The sampled-sphere radius must give positive finite k*r.');
end
if any(strcmp(backend, {'native_cpu', 'cuda_fp64'}))
    native = packaged_backend(backend);
    [radial, radial_two, diagnostics] = native( ...
        'radial', backend, 'h1', N, argument);
else
    [radial, radial_two, diagnostics] = drd_import.core.high_order_spherical_radial( ...
        'h1', 1:N, argument);
end
if any(~isfinite(real(radial))) || any(~isfinite(imag(radial))) || ...
        any(~isfinite(real(radial_two))) || ...
        any(~isfinite(imag(radial_two)))
    error('imported_swe:RadialRange', ...
        'Outgoing radial functions exceeded the FP64 range.');
end
end

function [radial, radial_two] = farfield_radial(N)
n = 1:N;
radial = sqrt(4*pi)*(-1i).^(n + 1);
radial_two = sqrt(4*pi)*(-1i).^n;
end

function backend = analysis_backend(options)
backend = option_text(options, 'analysis_backend', 'auto');
if strcmp(backend, 'auto')
    if packaged_backend_available('cuda_fp64')
        backend = 'cuda_fp64';
    elseif packaged_backend_available('native_cpu')
        backend = 'native_cpu';
    else
        backend = 'serial_mcode';
    end
end
if strcmp(backend, 'host_parallel')
    if exist('OCTAVE_VERSION', 'builtin') ~= 0
        backend = 'octave_parallel';
    else
        backend = 'matlab_parallel';
    end
end
if strcmp(backend, 'matlab_parallel') && exist('OCTAVE_VERSION', 'builtin') ~= 0
    error('imported_swe:Backend', ...
        'matlab_parallel is unavailable in GNU Octave.');
elseif strcmp(backend, 'octave_parallel') && ...
        exist('OCTAVE_VERSION', 'builtin') == 0
    error('imported_swe:Backend', ...
        'octave_parallel is unavailable in MATLAB.');
end
end

function available = packaged_backend_available(backend)
available = ~isempty(packaged_backend(backend, false));
end

function handle = packaged_backend(backend, issue_error)
if nargin < 2, issue_error = true; end
handle = [];
root = fileparts(fileparts(mfilename('fullpath')));
if strcmp(backend, 'cuda_fp64') || strcmp(backend, 'cuda')
    branch = 'cuda';
else
    branch = 'native_cpu';
end
backend_dir = drd_import.resource_path(root, 'backends', branch, ...
    'fp64_compat', 'imported_swe_native');
if exist(backend_dir, 'dir') ~= 7
    if issue_error
        error('imported_swe:BackendUnavailable', ...
            'Packaged Imported SWE backend directory is missing.');
    end
    return;
end
name = ['drd_import.backends.' branch ...
    '.fp64_compat.imported_swe_native.imported_swe_native_analyze'];
if ~isempty(which(name))
    candidate = str2func(name);
    if candidate('available', backend), handle = candidate; end
end
end

function value = option_text(options, name, fallback)
value = fallback;
if isstruct(options) && isfield(options, name) && ~isempty(options.(name))
    value = lower(strrep(strtrim(char(options.(name))), '-', '_'));
end
end

function value = option_value(options, name, fallback)
value = fallback;
if isstruct(options) && isfield(options, name) && ~isempty(options.(name))
    value = double(options.(name));
end
end
