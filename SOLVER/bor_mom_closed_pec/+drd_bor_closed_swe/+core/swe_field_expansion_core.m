function [electric, magnetic, detail] = swe_field_expansion_core( ...
        Q, N, radius, theta, phi, phys, ~, options)
%SWE_FIELD_EXPANSION_CORE Serial scaled DD/QD Hansen synthesis.
precision = lower(strtrim(char(options.precision)));
if strcmp(precision, 'fp64_scaled')
    limbs = 1;
elseif strcmp(precision, 'double_double')
    limbs = 2;
elseif strcmp(precision, 'quad_double')
    limbs = 4;
else
    error('swe_field:ExpansionPrecision', ...
        'The serial expansion evaluator supports DD and QD only.');
end
N = double(N);
[Q, sparse_input] = dense_coefficients(Q, N);
payload = prepare_payload(options, N, limbs, precision);
radius = double(radius(:));
theta = double(theta(:));
phi = double(phi(:));
point_count = numel(radius);
geometry = drd_bor_closed_swe.core.swe_field_geometry_input(radius, options, phys);
if numel(theta) ~= point_count || numel(phi) ~= point_count
    error('swe_field:ExpansionPointCount', ...
        'Radius, theta and phi must contain the same number of points.');
end
operation = lower(strtrim(char(option(options, 'operation', 'near'))));
farfield = any(strcmp(operation, ...
    {'far', 'far_pattern', 'far_at_radius', 'far_grid'}));
electric = complex(zeros(point_count, 3));
magnetic = complex(zeros(point_count, 3));
electric_values = cell(point_count, 3);
magnetic_values = cell(point_count, 3);
started = tic;
for point = 1:point_count
    [electric_value, magnetic_value] = evaluate_point( ...
        Q, payload, N, radius(point), theta(point), phi(point), ...
        phys, farfield, limbs, reshape(geometry(point,:,:),40,[]));
    for component = 1:3
        electric_values{point, component} = electric_value{component};
        magnetic_values{point, component} = magnetic_value{component};
        electric(point, component) = capprox(electric_value{component});
        magnetic(point, component) = capprox(magnetic_value{component});
    end
end
detail = struct( ...
    'implementation', 'serial_mcode_scaled_expansion', ...
    'backend', 'mcode_serial', ...
    'precision', precision, ...
    'component_count', limbs, ...
    'point_count', point_count, ...
    'elapsed_seconds', toc(started), ...
    'mantissa_exponent_propagated', true, ...
    'parallel_execution', false, ...
    'sparse_input_expanded', sparse_input, ...
    'precision_payload_used', ~isempty(payload), ...
    'E_precision_components', pack_values(electric_values, limbs), ...
    'H_precision_components', pack_values(magnetic_values, limbs));
end

function world = generated_direction_core(seed,ts,p,limbs)
z = xfrom(seed,limbs); one = xfrom(1,limbs);
for iteration = 1:20
    previous = one; pn = z;
    for n = 2:ts
        next = xdivide(xsubtract(xscale(xmultiply(z,pn),2*n-1),xscale(previous,n-1)),xfrom(n,limbs));
        previous = pn; pn = next;
    end
    derivative = xdivide(xscale(xsubtract(xmultiply(z,pn),previous),ts),xsubtract(xmultiply(z,z),one));
    next = xsubtract(z,xdivide(pn,derivative));
    if isequal(next,z), break; end
    z = next;
end
st = xsqrt(xsubtract(one,xmultiply(z,z)));
angle = xdivide(xscale(xconstant_pi(limbs),2*p),xfrom(2*ts-1,limbs));
[sp,cp] = xsincos(angle);
world = {xmultiply(st,cp),xmultiply(st,sp),z};
end

function [Q, sparse_input] = dense_coefficients(Q, N)
sparse_input = ~isnumeric(Q);
if ~sparse_input
    Q = complex(double(Q));
    return;
end
required = {'N', 'm', 'start_degree', 'end_degree', 'offsets', ...
    'q1_scaled', 'q2_scaled'};
if ~isstruct(Q) || ~all(isfield(Q, required)) || double(Q.N) ~= N
    error('swe_field:SparseModel', ...
        'The sparse Hansen coefficient structure is incomplete.');
end
alpha = drd_bor_closed_swe.core.swe_field_alpha(N);
Q1 = complex(zeros(2 .* N + 1, N));
Q2 = complex(zeros(2 .* N + 1, N));
for index = 1:numel(Q.m)
    m = double(Q.m(index));
    degrees = double(Q.start_degree(index)):double(Q.end_degree(index));
    slots = double(Q.offsets(index)) + (1:numel(degrees));
    row = m + N + 1;
    Q1(row, degrees) = Q.q1_scaled(slots).' ./ alpha(row, degrees);
    Q2(row, degrees) = Q.q2_scaled(slots).' ./ alpha(row, degrees);
end
dense = complex(zeros(2, 2 .* N + 1, N));
dense(1, :, :) = reshape(Q1, 1, 2 .* N + 1, N);
dense(2, :, :) = reshape(Q2, 1, 2 .* N + 1, N);
Q = dense;
end

function s = geometry_value(g,column,limbs)
s=szero(limbs);
for l=1:limbs
    s=sadd(s,snormalize(xfrom(g(column,1+l),limbs),g(column,1+limbs+l)));
end
end

function value=real_argument(s)
value=pow2(s.m,s.e);
if any(~isfinite(value)) || (any(s.m~=0) && ~any(value~=0))
    error('swe_field:PhysicalInputRange','A dimensionless physical argument exceeds the selected real range.');
end
end
function s=scaled_sqrt(s)
if mod(s.e,2), s.m=xscale(s.m,2); s.e=s.e-1; end
s=snormalize(xsqrt(s.m),s.e/2);
end
function [electric, magnetic] = evaluate_point( ...
        Q, payload, N, radius, theta, phi, phys, farfield, limbs, geometry)
input=@(column) geometry_value(geometry,column,limbs);
k=smultiply_x(sdivide(input(21),input(22)),xscale(xconstant_pi(limbs),2));
eta=scaled_sqrt(sdivide(input(23),input(24)));
if geometry(27)==1, k=input(25);
elseif geometry(27)==2, k=sdivide(sfrom_x(xscale(xconstant_pi(limbs),2)),input(30)); end
if geometry(28)==1, eta=input(26);
elseif geometry(28)==2, eta=sdivide(sfrom_x(xfrom(1,limbs)),input(29)); end
r=input(1);
sine_theta=xzero(limbs); cosine_theta=xfrom(1,limbs);
sine_phi=xzero(limbs); cosine_phi=xfrom(1,limbs);
if geometry(20)==0
    [sine_theta,cosine_theta]=xsincos(xfrom(theta,limbs));
    [sine_phi,cosine_phi]=xsincos(xfrom(phi,limbs));
end
if geometry(20)~=0
    world={input(2),input(3),input(4)};
    if geometry(20)==3
        generated=generated_direction_core(geometry(4),geometry(3),geometry(2),limbs);
        for j=1:3, world{j}=sfrom_x(generated{j}); end
    end
    local=cell(1,3);
    for c=1:3
        local{c}=szero(limbs);
        for j=1:3
            v=world{j};
            if geometry(20)==1
                if geometry(31), v=ssubtract(v,input(16+j));
                else, v=ssubtract(v,input(13+j)); end
            end
            local{c}=sadd(local{c},smultiply(v,input(4+j+3*(c-1))));
        end
        if geometry(20)==1 && ~geometry(31), local{c}=ssubtract(local{c},input(16+c)); end
    end
    xy=scaled_sqrt(sadd(smultiply(local{1},local{1}),smultiply(local{2},local{2})));
    r=scaled_sqrt(sadd(smultiply(xy,xy),smultiply(local{3},local{3})));
    if all(r.m==0), error('swe_field:Origin','A target coincides with the expansion center.'); end
    if geometry(20)==1
        validity=ssubtract(r,input(32));
        if validity.m(1)<0, error('swe_field:Validity','A target lies inside the outgoing-SWE validity sphere.'); end
    end
    sine_theta=real_argument(sdivide(xy,r)); cosine_theta=real_argument(sdivide(local{3},r));
    if all(xy.m==0), cosine_phi=xfrom(1,limbs); sine_phi=xzero(limbs);
    else, cosine_phi=real_argument(sdivide(local{1},xy)); sine_phi=real_argument(sdivide(local{2},xy)); end
end
if farfield, argument=xfrom(1,limbs);
else, argument=real_argument(smultiply(k,r)); end
[radial, radial_two] = radial_functions(N, argument, farfield, limbs);
total = cell(1, 6);
for index = 1:6, total{index} = czero(limbs); end

diagonal_p = sfrom_x(xdivide(xfrom(1, limbs), ...
    xsqrt(xfrom(2, limbs))));
diagonal_d = szero(limbs);
for absolute_m = 0:N
    previous_p = diagonal_p;
    previous_d = diagonal_d;
    p_values = cell(1, N + 1);
    d_values = cell(1, N + 1);
    for index = 1:(N + 1)
        p_values{index} = szero(limbs);
        d_values{index} = szero(limbs);
    end
    if absolute_m >= 1
        p_values{absolute_m + 1} = previous_p;
        d_values{absolute_m + 1} = previous_d;
    end
    if absolute_m < N
        factor = xsqrt(xfrom(2 .* absolute_m + 3, limbs));
        current_p = smultiply_x(previous_p, ...
            xmultiply(factor, cosine_theta));
        current_d = smultiply_x(sadd( ...
            smultiply_x(previous_p, xscale(sine_theta, -1)), ...
            smultiply_x(previous_d, cosine_theta)), factor);
        p_values{absolute_m + 2} = current_p;
        d_values{absolute_m + 2} = current_d;
        for n = (absolute_m + 2):N
            nn = xfrom(n, limbs);
            mm = xfrom(absolute_m, limbs);
            nn_squared = xmultiply(nn, nn);
            mm_squared = xmultiply(mm, mm);
            a = xsqrt(xdivide( ...
                xsubtract(xscale(nn_squared, 4), xfrom(1, limbs)), ...
                xsubtract(nn_squared, mm_squared)));
            nm1 = xfrom(n - 1, limbs);
            b = xsqrt(xdivide(xmultiply( ...
                xfrom(2 .* n + 1, limbs), ...
                xsubtract(xmultiply(nm1, nm1), mm_squared)), ...
                xmultiply(xfrom(2 .* n - 3, limbs), ...
                xsubtract(nn_squared, mm_squared))));
            next_p = ssubtract(smultiply_x(current_p, ...
                xmultiply(a, cosine_theta)), smultiply_x(previous_p, b));
            next_d = ssubtract(smultiply_x(sadd( ...
                smultiply_x(current_p, xscale(sine_theta, -1)), ...
                smultiply_x(current_d, cosine_theta)), a), ...
                smultiply_x(previous_d, b));
            previous_p = current_p;
            previous_d = current_d;
            current_p = next_p;
            current_d = next_d;
            p_values{n + 1} = current_p;
            d_values{n + 1} = current_d;
        end
    end
    if absolute_m == 0, signs = 1; else, signs = [1, -1]; end
    for sign_value = signs
        m = sign_value .* absolute_m;
        row = m + N + 1;
        phase = cfrom_complex(1,limbs);
        base = cfrom_xy(cosine_phi,sign(m)*sine_phi);
        power = abs(m);
        while power > 0
            if mod(power,2), phase = cmultiply(phase,base); end
            base = cmultiply(base,base); power = floor(power/2);
        end
        for n = max(1, absolute_m):N
            p = p_values{n + 1};
            d = d_values{n + 1};
            if abs(xapprox(sine_theta)) > 1e-12
                v = sdivide_x(p, sine_theta);
            elseif absolute_m == 1
                if xapprox(cosine_theta) >= 0
                    v = d;
                else
                    v = snegate(d);
                end
            else
                v = szero(limbs);
            end
            alpha = alpha_value(n, m, limbs);
            total = add_mode(total, Q, payload, N, row, n, m, ...
                p, d, v, argument, alpha, phase, radial, ...
                radial_two, farfield, limbs);
        end
    end
    if absolute_m < N
        next_m = absolute_m + 1;
        factor = xsqrt(xdivide(xfrom(2 .* next_m + 1, limbs), ...
            xfrom(2 .* next_m, limbs)));
        next_p = smultiply_x(diagonal_p, ...
            xmultiply(factor, sine_theta));
        next_d = smultiply_x(sadd( ...
            smultiply_x(diagonal_p, cosine_theta), ...
            smultiply_x(diagonal_d, sine_theta)), factor);
        diagonal_p = next_p;
        diagonal_d = next_d;
    end
end

electric_scale=sdivide(k,scaled_sqrt(eta));
magnetic_scale=cfrom_sr(szero(limbs),snegate(smultiply(k,scaled_sqrt(eta))));
for component = 1:3
    total{component} = cmultiply_sr(total{component}, electric_scale);
    total{component + 3} = cmultiply(total{component + 3}, magnetic_scale);
end

sin_cos = xmultiply(sine_theta, cosine_phi);
cos_cos = xmultiply(cosine_theta, cosine_phi);
sin_sin = xmultiply(sine_theta, sine_phi);
cos_sin = xmultiply(cosine_theta, sine_phi);
electric = cell(1, 3);
magnetic = cell(1, 3);
electric{1} = cadd(cadd(cmultiply_x(total{1}, sin_cos), ...
    cmultiply_x(total{2}, cos_cos)), ...
    cmultiply_x(total{3}, xscale(sine_phi, -1)));
electric{2} = cadd(cadd(cmultiply_x(total{1}, sin_sin), ...
    cmultiply_x(total{2}, cos_sin)), cmultiply_x(total{3}, cosine_phi));
electric{3} = cadd(cmultiply_x(total{1}, cosine_theta), ...
    cmultiply_x(total{2}, xscale(sine_theta, -1)));
magnetic{1} = cadd(cadd(cmultiply_x(total{4}, sin_cos), ...
    cmultiply_x(total{5}, cos_cos)), ...
    cmultiply_x(total{6}, xscale(sine_phi, -1)));
magnetic{2} = cadd(cadd(cmultiply_x(total{4}, sin_sin), ...
    cmultiply_x(total{5}, cos_sin)), cmultiply_x(total{6}, cosine_phi));
magnetic{3} = cadd(cmultiply_x(total{4}, cosine_theta), ...
    cmultiply_x(total{5}, xscale(sine_theta, -1)));
end

function total = add_mode(total, Q, payload, N, row, n, m, ...
        p, d, v, argument, alpha, phase, radial, radial_two, ...
        farfield, limbs)
q1 = coefficient(Q, payload, 1, row, n, N, limbs);
q2 = coefficient(Q, payload, 2, row, n, N, limbs);
p_phase = cmultiply_sr(phase, p);
d_phase = cmultiply_sr(phase, d);
v_phase = cmultiply(cmultiply_sr(phase, v), ...
    cfrom_xy(xzero(limbs), xfrom(m, limbs)));
r1 = radial{n};
r2 = radial_two{n};
if ~farfield
    beta = xdivide(xfrom(n .* (n + 1), limbs), argument);
    total{1} = cadd(total{1}, cmultiply_x(cmultiply( ...
        cmultiply(r1, p_phase), q2), xmultiply(alpha, beta)));
    total{4} = cadd(total{4}, cmultiply_x(cmultiply( ...
        cmultiply(r1, p_phase), q1), xmultiply(alpha, beta)));
end
e_theta = cadd(cmultiply(cmultiply(r1, v_phase), q1), ...
    cmultiply(cmultiply(r2, d_phase), q2));
e_phi = cadd(cnegate(cmultiply(cmultiply(r1, d_phase), q1)), ...
    cmultiply(cmultiply(r2, v_phase), q2));
h_theta = cadd(cmultiply(cmultiply(r1, v_phase), q2), ...
    cmultiply(cmultiply(r2, d_phase), q1));
h_phi = cadd(cnegate(cmultiply(cmultiply(r1, d_phase), q2)), ...
    cmultiply(cmultiply(r2, v_phase), q1));
total{2} = cadd(total{2}, cmultiply_x(e_theta, alpha));
total{3} = cadd(total{3}, cmultiply_x(e_phi, alpha));
total{5} = cadd(total{5}, cmultiply_x(h_theta, alpha));
total{6} = cadd(total{6}, cmultiply_x(h_phi, alpha));
end

function [radial, radial_two] = radial_functions(N, argument, farfield, limbs)
radial = cell(1, N);
radial_two = cell(1, N);
if farfield
    scale = xsqrt(xscale(xconstant_pi(limbs), 4));
    for n = 1:N
        radial{n} = cmultiply_x(phase_minus_i(n + 1, limbs), scale);
        radial_two{n} = cmultiply_x(phase_minus_i(n, limbs), scale);
    end
    return;
end
highest = N + 1;
j = cell(1, highest + 1);
y = cell(1, highest + 1);
[sine, cosine] = xsincos(argument);
argument_squared = xmultiply(argument, argument);
j{1} = sfrom_x(xdivide(sine, argument));
y{1} = sfrom_x(xscale(xdivide(cosine, argument), -1));
j{2} = sfrom_x(xsubtract(xdivide(sine, argument_squared), ...
    xdivide(cosine, argument)));
y{2} = sfrom_x(xsubtract(xscale(xdivide(cosine, ...
    argument_squared), -1), xdivide(sine, argument)));
if xapprox(argument) > N + 20
    for n = 1:(highest - 1)
        factor = xdivide(xfrom(2 .* n + 1, limbs), argument);
        j{n + 2} = ssubtract(smultiply_x(j{n + 1}, factor), j{n});
    end
else
    limit = max(highest + 32, highest + ...
        floor(1.5 .* sqrt(N + 1) + 16));
    work = cell(1, limit + 2);
    for index = 1:(limit + 2), work{index} = szero(limbs); end
    work{limit + 1} = sfrom_x(xfrom(1, limbs));
    for n = limit:-1:1
        factor = xdivide(xfrom(2 .* n + 1, limbs), argument);
        work{n} = ssubtract(smultiply_x(work{n + 1}, factor), ...
            work{n + 2});
    end
    normalization = sdivide(j{1}, work{1});
    for n = 0:highest
        j{n + 1} = smultiply(work{n + 1}, normalization);
    end
end
for n = 1:(highest - 1)
    factor = xdivide(xfrom(2 .* n + 1, limbs), argument);
    y{n + 2} = ssubtract(smultiply_x(y{n + 1}, factor), y{n});
end
for n = 1:N
    lower = cfrom_sr(j{n}, y{n});
    current = cfrom_sr(j{n + 1}, y{n + 1});
    upper = cfrom_sr(j{n + 2}, y{n + 2});
    radial{n} = current;
    radial_two{n} = cdivide_x(cadd( ...
        cmultiply_x(lower, xfrom(n + 1, limbs)), ...
        cnegate(cmultiply_x(upper, xfrom(n, limbs)))), ...
        xfrom(2 .* n + 1, limbs));
end
end

function value = alpha_value(n, m, limbs)
denominator = xsqrt(xmultiply(xscale(xconstant_pi(limbs), 2), ...
    xfrom(n .* (n + 1), limbs)));
value = xdivide(xfrom(1, limbs), denominator);
if m > 0 && mod(m, 2) ~= 0, value = xscale(value, -1); end
end

function value = phase_minus_i(power, limbs)
switch mod(power, 4)
    case 0, value = cfrom_xy(xfrom(1, limbs), xzero(limbs));
    case 1, value = cfrom_xy(xzero(limbs), xfrom(-1, limbs));
    case 2, value = cfrom_xy(xfrom(-1, limbs), xzero(limbs));
    otherwise, value = cfrom_xy(xzero(limbs), xfrom(1, limbs));
end
end

function value = coefficient(Q, payload, family, row, n, N, limbs)
if isempty(payload)
    value = cfrom_complex(Q(family, row, n), limbs);
    return;
end
mode_index = payload.lookup(row);
if mode_index == 0
    value = czero(limbs);
    return;
end
if family == 1, data = payload.Q1; else, data = payload.Q2; end
real_value = szero(limbs);
imag_value = szero(limbs);
for component = 1:limbs
    real_component = xzero(limbs);
    real_component(1) = double(data.real_limb( ...
        mode_index, n, component));
    imag_component = xzero(limbs);
    imag_component(1) = double(data.imag_limb( ...
        mode_index, n, component));
    real_value = sadd(real_value, snormalize(real_component, ...
        double(data.real_exponent2(mode_index, n, component))));
    imag_value = sadd(imag_value, snormalize(imag_component, ...
        double(data.imag_exponent2(mode_index, n, component))));
end
value = cfrom_sr(real_value, imag_value);
end

function payload = prepare_payload(options, N, limbs, precision)
payload = [];
if ~isstruct(options) || ~isfield(options, 'Q_precision') || ...
        isempty(options.Q_precision)
    return;
end
payload = options.Q_precision;
required = {'format_id', 'precision', 'component_count', 'order_N', ...
    'm_values', 'Q1', 'Q2'};
if ~isstruct(payload) || ~isscalar(payload) || ...
        ~all(isfield(payload, required)) || ...
        ~strcmp(char(payload.format_id), 'drd_hansen_q_binary_limb_v1') || ...
        ~strcmp(lower(strtrim(char(payload.precision))), precision) || ...
        double(payload.component_count) ~= limbs || ...
        double(payload.order_N) ~= N
    error('swe_field:PrecisionPayload', ...
        'The Hansen-Q precision payload does not match this evaluation.');
end
m_values = reshape(double(payload.m_values), 1, []);
if numel(unique(m_values)) ~= numel(m_values) || ...
        any(m_values ~= round(m_values)) || any(abs(m_values) > N)
    error('swe_field:PrecisionPayload', ...
        'The Hansen-Q precision payload contains invalid m modes.');
end
fields = {'real_limb', 'real_exponent2', ...
    'imag_limb', 'imag_exponent2'};
expected = numel(m_values) .* N .* limbs;
for family = {'Q1', 'Q2'}
    data = payload.(family{1});
    if ~isstruct(data) || ~all(isfield(data, fields))
        error('swe_field:PrecisionPayload', ...
            '%s has no complete precision arrays.', family{1});
    end
    for field = fields
        if numel(data.(field{1})) ~= expected
            error('swe_field:PrecisionPayload', ...
                '%s.%s has inconsistent dimensions.', ...
                family{1}, field{1});
        end
    end
end
payload.lookup = zeros(1, 2 .* N + 1);
for index = 1:numel(m_values)
    payload.lookup(m_values(index) + N + 1) = index;
end
end

function payload = pack_values(values, limbs)
[rows, columns] = size(values);
real_components = zeros(rows, columns, limbs);
imag_components = zeros(rows, columns, limbs);
real_exponent2 = zeros(rows, columns, 'int64');
imag_exponent2 = zeros(rows, columns, 'int64');
for row = 1:rows
    for column = 1:columns
        value = values{row, column};
        real_components(row, column, :) = reshape(value.r.m, 1, 1, limbs);
        imag_components(row, column, :) = reshape(value.i.m, 1, 1, limbs);
        real_exponent2(row, column) = int64(value.r.e);
        imag_exponent2(row, column) = int64(value.i.e);
    end
end
payload = struct('real_components', real_components, ...
    'imag_components', imag_components, ...
    'real_exponent2', real_exponent2, ...
    'imag_exponent2', imag_exponent2, ...
    'component_count', limbs);
end

function value = czero(limbs)
value = cfrom_sr(szero(limbs), szero(limbs));
end

function value = cfrom_complex(input, limbs)
value = cfrom_xy(xfrom(real(input), limbs), xfrom(imag(input), limbs));
end

function value = cfrom_xy(real_value, imag_value)
value = cfrom_sr(sfrom_x(real_value), sfrom_x(imag_value));
end

function value = cfrom_sr(real_value, imag_value)
value = struct('r', real_value, 'i', imag_value);
end

function value = cadd(first, second)
value = cfrom_sr(sadd(first.r, second.r), sadd(first.i, second.i));
end

function value = cnegate(input)
value = cfrom_sr(snegate(input.r), snegate(input.i));
end

function value = cmultiply(first, second)
value = cfrom_sr(ssubtract(smultiply(first.r, second.r), ...
    smultiply(first.i, second.i)), sadd(smultiply(first.r, second.i), ...
    smultiply(first.i, second.r)));
end

function value = cmultiply_sr(input, factor)
value = cfrom_sr(smultiply(input.r, factor), smultiply(input.i, factor));
end

function value = cmultiply_x(input, factor)
value = cfrom_sr(smultiply_x(input.r, factor), ...
    smultiply_x(input.i, factor));
end

function value = cdivide_x(input, divisor)
value = cfrom_sr(sdivide_x(input.r, divisor), ...
    sdivide_x(input.i, divisor));
end

function value = capprox(input)
value = sapprox(input.r) + 1i .* sapprox(input.i);
end

function value = szero(limbs)
value = struct('m', xzero(limbs), 'e', 0);
end

function value = sfrom_x(input)
value = snormalize(input, 0);
end

function value = snormalize(mantissa, exponent)
value = struct('m', mantissa, 'e', exponent);
approximation = sum(mantissa);
if approximation == 0
    value.m(:) = 0;
    value.e = 0;
    return;
end
[~, shift] = log2(abs(approximation));
value.m = pow2(value.m, -shift);
value.e = value.e + shift;
end

function value = sadd(first, second)
if all(first.m == 0), value = second; return; end
if all(second.m == 0), value = first; return; end
if first.e < second.e
    temporary = first;
    first = second;
    second = temporary;
end
difference = first.e - second.e;
if difference > 53 .* numel(first.m) + 4
    value = first;
    return;
end
value = snormalize(real_accumulate([first.m, ...
    pow2(second.m, -difference)], numel(first.m)), first.e);
end

function value = snegate(input)
value = input;
value.m = -value.m;
end

function value = ssubtract(first, second)
value = sadd(first, snegate(second));
end

function value = smultiply(first, second)
if all(first.m == 0) || all(second.m == 0)
    value = szero(numel(first.m));
    return;
end
value = snormalize(real_multiply(first.m, second.m, ...
    numel(first.m)), first.e + second.e);
end

function value = smultiply_x(input, factor)
if all(input.m == 0) || all(factor == 0)
    value = szero(numel(input.m));
    return;
end
value = snormalize(real_multiply(input.m, factor, ...
    numel(input.m)), input.e);
end

function value = sdivide(first, second)
if all(second.m == 0)
    error('swe_field:ExpansionDivide', 'Scaled denominator is zero.');
end
value = snormalize(real_divide(first.m, second.m, ...
    numel(first.m)), first.e - second.e);
end

function value = sdivide_x(input, divisor)
if all(divisor == 0)
    error('swe_field:ExpansionDivide', 'Expansion denominator is zero.');
end
value = snormalize(real_divide(input.m, divisor, ...
    numel(input.m)), input.e);
end

function value = sapprox(input)
value = pow2(sum(input.m), input.e);
end

function value = xfrom(input, limbs)
value = zeros(1, limbs);
value(1) = double(input);
end

function value = xzero(limbs)
value = zeros(1, limbs);
end

function value = xconstant_pi(limbs)
components = [3.141592653589793116e+00, ...
    1.224646799147353207e-16, -2.994769809718339666e-33, ...
    1.112454220863365282e-49];
value = components(1:limbs);
end

function value = xadd(first, second)
value = real_accumulate([first, second], numel(first));
end

function value = xsubtract(first, second)
value = xadd(first, -second);
end

function value = xscale(input, factor)
value = real_multiply(input, xfrom(factor, numel(input)), numel(input));
end

function value = xmultiply(first, second)
value = real_multiply(first, second, numel(first));
end

function value = xdivide(numerator, denominator)
if all(denominator == 0)
    error('swe_field:ExpansionDivide', 'Expansion denominator is zero.');
end
value = real_divide(numerator, denominator, numel(numerator));
end

function value = xsqrt(input)
if xapprox(input) < 0
    error('swe_field:ExpansionSqrt', ...
        'Negative real square-root input.');
end
value = real_sqrt(input, numel(input));
end

function [sine, cosine] = xsincos(angle)
limbs = numel(angle);
half_pi = xscale(xconstant_pi(limbs), 0.5);
quadrant = round(xapprox(angle) ./ (pi ./ 2));
remainder = xsubtract(angle, xscale(half_pi, quadrant));
square = xmultiply(remainder, remainder);
sine_term = remainder;
cosine_term = xfrom(1, limbs);
sine_value = sine_term;
cosine_value = cosine_term;
for order = 1:(18 + 12 .* limbs)
    sine_term = -xdivide(xmultiply(sine_term, square), ...
        xfrom((2 .* order) .* (2 .* order + 1), limbs));
    cosine_term = -xdivide(xmultiply(cosine_term, square), ...
        xfrom((2 .* order - 1) .* (2 .* order), limbs));
    sine_value = xadd(sine_value, sine_term);
    cosine_value = xadd(cosine_value, cosine_term);
end
switch mod(quadrant, 4)
    case 0, sine = sine_value; cosine = cosine_value;
    case 1, sine = cosine_value; cosine = -sine_value;
    case 2, sine = -sine_value; cosine = -cosine_value;
    otherwise, sine = -cosine_value; cosine = sine_value;
end
end

function value = xapprox(input)
value = sum(input);
end

function output = real_multiply(first, second, limbs)
terms = zeros(1, 2 .* limbs .* limbs);
term = 0;
for first_index = 1:limbs
    for second_index = 1:limbs
        [product, residual] = two_product( ...
            first(first_index), second(second_index));
        term = term + 1; terms(term) = product;
        term = term + 1; terms(term) = residual;
    end
end
output = real_accumulate(terms, limbs);
end

function output = real_accumulate(terms, limbs)
output = zeros(1, limbs);
for term = terms
    residual = term;
    for index = 1:limbs
        [output(index), residual] = two_sum(output(index), residual);
    end
end
for pass = 1:2
    for index = 1:(limbs - 1)
        [output(index), output(index + 1)] = ...
            two_sum(output(index), output(index + 1));
    end
end
end

function output = real_divide(numerator, denominator, limbs)
output = zeros(1, limbs);
residual = numerator;
for iteration = 1:limbs
    term = residual(1) ./ denominator(1);
    output = real_accumulate([output, term], limbs);
    residual = real_accumulate([residual, ...
        -real_multiply(denominator, ...
        [term, zeros(1, limbs - 1)], limbs)], limbs);
end
end

function output = real_sqrt(input, limbs)
if all(input == 0)
    output = zeros(1, limbs);
    return;
end
output = [sqrt(sum(input)), zeros(1, limbs - 1)];
for iteration = 1:(limbs + 2)
    quotient = real_divide(input, output, limbs);
    output = real_accumulate([output, quotient], limbs);
    output = real_multiply(output, ...
        [0.5, zeros(1, limbs - 1)], limbs);
end
end

function [product, error_value] = two_product(first, second)
product = first .* second;
splitter = 134217729;
first_split = splitter .* first;
first_high = first_split - (first_split - first);
first_low = first - first_high;
second_split = splitter .* second;
second_high = second_split - (second_split - second);
second_low = second - second_high;
error_value = ((first_high .* second_high - product) + ...
    first_high .* second_low + first_low .* second_high) + ...
    first_low .* second_low;
end

function [sum_value, error_value] = two_sum(first, second)
sum_value = first + second;
second_virtual = sum_value - first;
first_virtual = sum_value - second_virtual;
error_value = (first - first_virtual) + (second - second_virtual);
end

function value = option(input, name, fallback)
value = fallback;
if isstruct(input) && isfield(input, name) && ~isempty(input.(name))
    value = input.(name);
end
end
