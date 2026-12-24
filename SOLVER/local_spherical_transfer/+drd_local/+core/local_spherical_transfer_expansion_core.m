function [field, model, info] = local_spherical_transfer_expansion_core( ...
        source, target, phys, options, precision)
%LOCAL_SPHERICAL_TRANSFER_EXPANSION_CORE Serial scaled DD/QD local expansion.
[limbs, bits] = precision_layout(precision);
[input, radii, rings] = prepare_input(source, target, phys, options);
input.transport = options.current_transport;
started = tic;

projection_started = tic;
[Q1, Q2] = project_sources(input, rings, limbs, bits);
projection_seconds = toc(projection_started);
evaluation_started = tic;
[E, H, EP, HP] = evaluate_targets(input, Q1, Q2, limbs, bits);
evaluation_seconds = toc(evaluation_started);
elapsed = toc(started);

field = struct('xyz_m', input.target_xyz, 'E_Vpm', E, 'H_Apm', H, ...
    'representation', 'full_finite_distance_field', ...
    'time_convention', 'exp(+j*omega*t)');
field.E_precision_components = drd_local.core.local_current_transport('field',pack_values(EP,limbs,precision,bits));
field.H_precision_components = drd_local.core.local_current_transport('field',pack_values(HP,limbs,precision,bits));
Q1_visible = visible_matrix(Q1);
Q2_visible = visible_matrix(Q2);
payload = precision_payload(input, precision, bits, limbs, Q1, Q2);
model = struct('method', ['modal_ring_interior_green_serial_', precision], ...
    'N', input.N, 'input_m_values', input.input_m, ...
    'internal_m_values', input.internal_m, ...
    'center_xyz_m', input.center, ...
    'source_radius_min_m', min(radii.source), ...
    'source_radius_max_m', max(radii.source), ...
    'target_radius_max_m', max(radii.target), ...
    'separation_ratio', max(radii.target)./min(radii.source), ...
    'Q1', Q1_visible, 'Q2', Q2_visible, ...
    'projection_seconds', projection_seconds, ...
    'evaluation_seconds', evaluation_seconds, ...
    'elapsed_seconds', elapsed, ...
    'input_time_convention', 'exp(+iwt)', ...
    'internal_time_convention', 'exp(-iwt)', ...
    'source_radial_family', input.hankel_family, ...
    'q1_factor', input.q1_factor_visible, ...
    'q2_factor', input.q2_factor_visible, ...
    'target_radial_family', 'regular_spherical_bessel_j', ...
    'Q_precision', payload);
info = struct('implementation', ...
    'serial_mcode_scaled_multiprecision_local_spherical_transfer', ...
    'backend', 'mcode_serial', 'precision', precision, ...
    'precision_bits', bits, 'elapsed_seconds', elapsed, ...
    'mantissa_exponent_propagated', true, ...
    'parallel_execution', false);
end

function [limbs, bits] = precision_layout(precision)
switch precision
    case 'fp64_scaled'
        limbs = 1; bits = 53;
    case 'double_double'
        limbs = 2; bits = 106;
    case 'quad_double'
        limbs = 4; bits = 212;
    otherwise
        error('local_spherical_transfer:ExpansionPrecision', ...
            'Serial expansion arithmetic does not support %s.', precision);
end
end

function [input, radii, rings] = prepare_input(source, target, phys, options)
required = {'xyz_m', 'J_Apm', 'dS_m2', 'ring_id'};
if ~isstruct(source) || ~all(isfield(source, required))
    error('local_spherical_transfer:Source', 'Source fields are incomplete.');
end
if ~isstruct(target) || ~isfield(target, 'xyz_m') || ...
        ~isstruct(phys) || ~all(isfield(phys, {'k', 'eta_0_imp'}))
    error('local_spherical_transfer:Input', ...
        'target.xyz_m and phys.k/eta_0_imp are required.');
end
expansion = option(options, 'expansion', struct());
if ~isstruct(expansion) || ...
        ~all(isfield(expansion, {'center_xyz_m', 'order_N'}))
    error('local_spherical_transfer:Expansion', ...
        'options.expansion requires center_xyz_m and order_N.');
end
input = struct('N', double(expansion.order_N), ...
    'source_xyz', double(source.xyz_m), ...
    'current', conj(complex(double(source.J_Apm))), ...
    'weights', double(source.dS_m2(:)), ...
    'ring_id', double(source.ring_id(:)), ...
    'target_xyz', double(target.xyz_m), ...
    'center', double(expansion.center_xyz_m(:).'), ...
    'input_m', double(option(expansion, 'm_values', ...
        -double(expansion.order_N):double(expansion.order_N))), ...
    'k_visible', double(phys.k), ...
    'eta_visible', double(phys.eta_0_imp), ...
    'hankel_family', lower(char(option(options, ...
        'source_hankel_family', 'h1'))), ...
    'q1_factor_visible', complex(option(options, 'q1_factor', 1)), ...
    'q2_factor_visible', complex(option(options, 'q2_factor', 1)));
input.internal_m = -input.input_m;
source_count = size(input.source_xyz, 1);
if size(input.source_xyz, 2) ~= 3 || ...
        ~isequal(size(input.current), [source_count, 3]) || ...
        numel(input.weights) ~= source_count || ...
        numel(input.ring_id) ~= source_count || ...
        size(input.target_xyz, 2) ~= 3 || isempty(input.target_xyz)
    error('local_spherical_transfer:Shape', 'Input arrays are inconsistent.');
end
if input.N < 1 || input.N ~= fix(input.N) || ...
        any(abs(input.input_m) > input.N) || ...
        any(input.input_m ~= fix(input.input_m))
    error('local_spherical_transfer:Modes', ...
        'N and all requested m values must be valid integers.');
end
if ~any(strcmp(input.hankel_family, {'h1', 'h2'}))
    error('local_spherical_transfer:HankelFamily', ...
        'source_hankel_family must be h1 or h2.');
end
relative_source = drd_local.core.local_current_transport('geometry',options.current_transport,false,true);
relative_target = drd_local.core.local_current_transport('geometry',options.current_transport,true,true);
radii.source = sqrt(sum(relative_source.^2, 2));
radii.target = sqrt(sum(relative_target.^2, 2));
if any(radii.target <= 0)
    error('local_spherical_transfer:Origin', ...
        'Targets must not lie at the expansion center.');
end
if max(radii.target) >= min(radii.source)
    error('local_spherical_transfer:Domain', ...
        'Every target must be strictly closer than every source point.');
end
rings = group_and_validate_rings(relative_source, input.ring_id);
end

function rings = group_and_validate_rings(relative, ring_id)
ids = unique(ring_id, 'stable');
rings = cell(numel(ids), 1);
for index = 1:numel(ids)
    rows = find(ring_id == ids(index));
    radius = sqrt(sum(relative(rows, :).^2, 2));
    theta = acos(max(-1, min(1, relative(rows, 3)./radius)));
    phi = sort(mod(atan2(relative(rows, 2), relative(rows, 1)), 2*pi));
    count = numel(rows);
    tolerance = 2e-10*max(1, mean(radius));
    if max(abs(radius - mean(radius))) > tolerance || ...
            max(abs(theta - mean(theta))) > 2e-10 || ...
            max(abs(diff(phi) - 2*pi/count)) > 2e-9
        error('local_spherical_transfer:RingGeometry', ...
            'Every source ring must have constant r/theta and uniform phi.');
    end
    rings{index} = rows;
end
end

function [Q1, Q2] = project_sources(input, rings, limbs, bits)
mode_count = numel(input.internal_m);
Q1 = zero_complex_matrix(mode_count, input.N, limbs);
Q2 = zero_complex_matrix(mode_count, input.N, limbs);
w = input.transport; tail = 7*w(1)+12+3*w(2);
k = physical_real(w,tail+1,limbs);
eta = physical_real(w,tail+2,limbs);
q1_factor = drd_local.core.local_current_transport('read',w,tail+3,limbs);
q2_factor = drd_local.core.local_current_transport('read',w,tail+4,limbs);
for mode_index = 1:mode_count
    m = input.internal_m(mode_index);
    absolute_m = abs(m);
    for ring_index = 1:numel(rings)
        [jr, jt, jp, radius, sine_theta, cosine_theta] = ...
            source_spectrum(input, rings{ring_index}, m, limbs);
        argument = sunscale(smultiply(k, radius));
        [radial, radial_two] = hankel_radial( ...
            input.N, argument, strcmp(input.hankel_family, 'h2'), ...
            limbs, bits);
        [p, d] = angular_basis( ...
            input.N, absolute_m, sine_theta, cosine_theta, limbs);
        for n = max(1, absolute_m):input.N
            v = angular_v(p{n + 1}, d{n + 1}, m, ...
                sine_theta, cosine_theta, limbs);
            first = cadd(cmultiply( ...
                cmultiply_sr(jt, v), cfrom_complex(-1i, limbs)), ...
                cnegate(cmultiply_sr(jp, d{n + 1})));
            Q1{mode_index, n} = cadd(Q1{mode_index, n}, ...
                cmultiply(first, radial{n}));
            beta = xdivide(xfrom(n*(n + 1), limbs), argument);
            radial_current = cmultiply_x( ...
                cmultiply_sr(jr, p{n + 1}), beta);
            second_tangent = cadd(cmultiply_sr(jt, d{n + 1}), ...
                cmultiply(cmultiply_sr(jp, v), ...
                cfrom_complex(-1i, limbs)));
            Q2{mode_index, n} = cadd(Q2{mode_index, n}, ...
                cadd(cmultiply(radial_current, radial{n}), ...
                cmultiply(second_tangent, radial_two{n})));
        end
    end
    for n = max(1, absolute_m):input.N
        alpha = alpha_value(n, m, limbs);
        scale = smultiply_x(smultiply(k,ssqrt(eta)),-alpha);
        Q1{mode_index, n} = cmultiply( ...
            cmultiply_sr(Q1{mode_index, n}, scale), q1_factor);
        Q2{mode_index, n} = cmultiply( ...
            cmultiply_sr(Q2{mode_index, n}, scale), q2_factor);
    end
end
end

function [jr_sum, jt_sum, jp_sum, radius, st, ct] = ...
        source_spectrum(input, rows, m, limbs)
jr_sum = czero(limbs); jt_sum = czero(limbs); jp_sum = czero(limbs);
radius = xzero(limbs); st = xzero(limbs); ct = xfrom(1, limbs);
for row_index = 1:numel(rows)
    point = rows(row_index);
    [~, ~, ~, radius_point, st_point, ct_point, cp, sp] = ...
        spherical_geometry(precise_point(input.transport,point,false,limbs), input.center, limbs);
    if row_index == 1
        radius = radius_point; st = st_point; ct = ct_point;
    end
    jx = precise_current(input.transport,point,1,limbs);
    jy = precise_current(input.transport,point,2,limbs);
    jz = precise_current(input.transport,point,3,limbs);
    jr = cadd(cadd(cmultiply_x(jx, xmultiply(st_point, cp)), ...
        cmultiply_x(jy, xmultiply(st_point, sp))), cmultiply_x(jz, ct_point));
    jt = cadd(cadd(cmultiply_x(jx, xmultiply(ct_point, cp)), ...
        cmultiply_x(jy, xmultiply(ct_point, sp))), ...
        cmultiply_x(jz, xscale(st_point, -1)));
    jp = cadd(cmultiply_x(jx, xscale(sp, -1)), cmultiply_x(jy, cp));
    phase = complex_integer_power( ...
        cfrom_xy(cp, xscale(sp, -1)), m, limbs);
    wv = drd_local.core.local_current_transport('read',input.transport,6*input.transport(1)+point,limbs);
    weight = wv.r;
    jr_sum = cadd(jr_sum, cmultiply_sr(cmultiply(jr, phase), weight));
    jt_sum = cadd(jt_sum, cmultiply_sr(cmultiply(jt, phase), weight));
    jp_sum = cadd(jp_sum, cmultiply_sr(cmultiply(jp, phase), weight));
end
end

function [E, H, EP, HP] = evaluate_targets(input, Q1, Q2, limbs, bits)
point_count = size(input.target_xyz, 1);
E = complex(zeros(point_count, 3));
H = complex(zeros(point_count, 3));
EP = cell(point_count,3); HP = cell(point_count,3);
w = input.transport; tail = 7*w(1)+12+3*w(2);
k = physical_real(w,tail+1,limbs);
eta = physical_real(w,tail+2,limbs);
e_scale = smultiply(k,ssqrt(eta));
h_scale = cmultiply_sr(cfrom_complex(-1i, limbs),sdivide(k,ssqrt(eta)));
for point = 1:point_count
    [~, ~, ~, radius, st, ct, cp, sp] = spherical_geometry( ...
        precise_point(input.transport,point,true,limbs), input.center, limbs);
    [radial, radial_two] = regular_radial( ...
        input.N, sunscale(smultiply(k, radius)), limbs, bits);
    er = czero(limbs); et = czero(limbs); ep = czero(limbs);
    hr = czero(limbs); ht = czero(limbs); hp = czero(limbs);
    for mode_index = 1:numel(input.internal_m)
        m = input.internal_m(mode_index);
        absolute_m = abs(m);
        phase = complex_integer_power(cfrom_xy(cp, sp), m, limbs);
        [p, d] = angular_basis(input.N, absolute_m, st, ct, limbs);
        for n = max(1, absolute_m):input.N
            v = angular_v(p{n + 1}, d{n + 1}, m, st, ct, limbs);
            alpha = alpha_value(n, m, limbs);
            phase_alpha = cmultiply_x(phase, alpha);
            beta = smultiply_x(radial{n}, xdivide( ...
                xfrom(n*(n + 1), limbs), sunscale(smultiply(k, radius))));
            first = Q1{mode_index, n};
            second = Q2{mode_index, n};
            er = cadd(er, cmultiply(phase_alpha, ...
                cmultiply_sr(cmultiply_sr(second, p{n + 1}), beta)));
            hr = cadd(hr, cmultiply(phase_alpha, ...
                cmultiply_sr(cmultiply_sr(first, p{n + 1}), beta)));
            iv_first = cmultiply(cmultiply_sr(first, v), ...
                cfrom_complex(1i, limbs));
            iv_second = cmultiply(cmultiply_sr(second, v), ...
                cfrom_complex(1i, limbs));
            et = cadd(et, cmultiply(phase_alpha, cadd( ...
                cmultiply_sr(iv_first, radial{n}), ...
                cmultiply_sr(cmultiply_sr(second, d{n + 1}), radial_two{n}))));
            ep = cadd(ep, cmultiply(phase_alpha, cadd( ...
                cnegate(cmultiply_sr(cmultiply_sr(first, d{n + 1}), ...
                radial{n})), cmultiply_sr(iv_second, radial_two{n}))));
            ht = cadd(ht, cmultiply(phase_alpha, cadd( ...
                cmultiply_sr(iv_second, radial{n}), ...
                cmultiply_sr(cmultiply_sr(first, d{n + 1}), radial_two{n}))));
            hp = cadd(hp, cmultiply(phase_alpha, cadd( ...
                cnegate(cmultiply_sr(cmultiply_sr(second, d{n + 1}), ...
                radial{n})), cmultiply_sr(iv_first, radial_two{n}))));
        end
    end
    er = cmultiply_sr(er, e_scale); et = cmultiply_sr(et, e_scale);
    ep = cmultiply_sr(ep, e_scale);
    hr = cmultiply(hr, h_scale); ht = cmultiply(ht, h_scale);
    hp = cmultiply(hp, h_scale);
    electric = spherical_to_cartesian(er, et, ep, st, ct, cp, sp);
    magnetic = spherical_to_cartesian(hr, ht, hp, st, ct, cp, sp);
    for component = 1:3
        electric{component}.i = snegate(electric{component}.i);
        magnetic{component}.i = snegate(magnetic{component}.i);
        EP{point,component} = electric{component}; HP{point,component} = magnetic{component};
        E(point, component) = capprox(electric{component});
        H(point, component) = capprox(magnetic{component});
    end
end
end

function output = spherical_to_cartesian(r, t, p, st, ct, cp, sp)
output = cell(1, 3);
output{1} = cadd(cadd(cmultiply_x(r, xmultiply(st, cp)), ...
    cmultiply_x(t, xmultiply(ct, cp))), cmultiply_x(p, xscale(sp, -1)));
output{2} = cadd(cadd(cmultiply_x(r, xmultiply(st, sp)), ...
    cmultiply_x(t, xmultiply(ct, sp))), cmultiply_x(p, cp));
output{3} = cadd(cmultiply_x(r, ct), cmultiply_x(t, xscale(st, -1)));
end

function [x, y, z, radius, st, ct, cp, sp] = ...
        spherical_geometry(point, center, limbs)
x = point{1}; y = point{2}; z = point{3};
rho = ssqrt(sadd(smultiply(x,x),smultiply(y,y)));
radius = ssqrt(sadd(smultiply(rho,rho),smultiply(z,z)));
st = sunscale(sdivide(rho,radius)); ct = sunscale(sdivide(z,radius));
if ~any(rho.m)
    cp = xfrom(1, limbs); sp = xzero(limbs);
else
    cp = sunscale(sdivide(x,rho)); sp = sunscale(sdivide(y,rho));
end
end

function value = angular_v(p, d, m, sine_theta, cosine_theta, limbs)
if xapprox(sine_theta) == 0
    if abs(m) == 1
        factor = m;
        if xapprox(cosine_theta) < 0, factor = -factor; end
        value = smultiply_x(d, xfrom(factor, limbs));
    else
        value = szero(limbs);
    end
else
    value = smultiply_x(p, xdivide(xfrom(m, limbs), sine_theta));
end
end

function [radial, radial_two] = hankel_radial(N, argument, second, limbs, bits)
j = regular_values(N, argument, limbs, bits);
y = cell(1, N + 2);
[sine_value, cosine_value] = xsincos(argument);
argument_squared = xmultiply(argument, argument);
y{1} = sfrom_x(xscale(xdivide(cosine_value, argument), -1));
y{2} = sfrom_x(xsubtract(xscale( ...
    xdivide(cosine_value, argument_squared), -1), ...
    xdivide(sine_value, argument)));
for n = 1:N
    factor = xdivide(xfrom(2*n + 1, limbs), argument);
    y{n + 2} = ssubtract(smultiply_x(y{n + 1}, factor), y{n});
end
sign_value = 1;
if second, sign_value = -1; end
radial = cell(1, N); radial_two = cell(1, N);
for n = 1:N
    radial{n} = cfrom_sr(j{n + 1}, ...
        smultiply_x(y{n + 1}, xfrom(sign_value, limbs)));
    j_two = sdivide_x(ssubtract( ...
        smultiply_x(j{n}, xfrom(n + 1, limbs)), ...
        smultiply_x(j{n + 2}, xfrom(n, limbs))), ...
        xfrom(2*n + 1, limbs));
    y_two = sdivide_x(ssubtract( ...
        smultiply_x(y{n}, xfrom(n + 1, limbs)), ...
        smultiply_x(y{n + 2}, xfrom(n, limbs))), ...
        xfrom(2*n + 1, limbs));
    radial_two{n} = cfrom_sr(j_two, ...
        smultiply_x(y_two, xfrom(sign_value, limbs)));
end
end

function [radial, radial_two] = regular_radial(N, argument, limbs, bits)
j = regular_values(N, argument, limbs, bits);
radial = cell(1, N); radial_two = cell(1, N);
for n = 1:N
    radial{n} = j{n + 1};
    radial_two{n} = sdivide_x(ssubtract( ...
        smultiply_x(j{n}, xfrom(n + 1, limbs)), ...
        smultiply_x(j{n + 2}, xfrom(n, limbs))), ...
        xfrom(2*n + 1, limbs));
end
end

function j = regular_values(N, argument, limbs, bits)
highest = N + 1;
j = cell(1, highest + 1);
[sine_value, cosine_value] = xsincos(argument);
argument_squared = xmultiply(argument, argument);
j{1} = sfrom_x(xdivide(sine_value, argument));
j{2} = sfrom_x(xsubtract(xdivide(sine_value, argument_squared), ...
    xdivide(cosine_value, argument)));
if xapprox(argument) > N + 20
    for n = 1:(highest - 1)
        factor = xdivide(xfrom(2*n + 1, limbs), argument);
        j{n + 2} = ssubtract(smultiply_x(j{n + 1}, factor), j{n});
    end
else
    limit = highest + max(96, bits + 16);
    work = cell(1, limit + 2);
    for index = 1:(limit + 2), work{index} = szero(limbs); end
    work{limit + 1} = sfrom_x(xfrom(1, limbs));
    for n = limit:-1:1
        factor = xdivide(xfrom(2*n + 1, limbs), argument);
        work{n} = ssubtract(smultiply_x(work{n + 1}, factor), work{n + 2});
    end
    normalization = sdivide(j{1}, work{1});
    for n = 0:highest
        j{n + 1} = smultiply(work{n + 1}, normalization);
    end
end
end

function [p, d] = angular_basis(N, absolute_m, sine_theta, cosine_theta, limbs)
p = cell(1, N + 1); d = cell(1, N + 1);
for index = 1:(N + 1), p{index} = szero(limbs); d{index} = szero(limbs); end
previous_p = sfrom_x(xdivide(xfrom(1, limbs), xsqrt(xfrom(2, limbs))));
previous_d = szero(limbs);
for order = 1:absolute_m
    factor = xsqrt(xdivide(xfrom(2*order + 1, limbs), ...
        xfrom(2*order, limbs)));
    next_p = smultiply_x(previous_p, xmultiply(factor, sine_theta));
    next_d = smultiply_x(sadd(smultiply_x(previous_p, cosine_theta), ...
        smultiply_x(previous_d, sine_theta)), factor);
    previous_p = next_p; previous_d = next_d;
end
p{absolute_m + 1} = previous_p; d{absolute_m + 1} = previous_d;
if absolute_m >= N, return; end
factor = xsqrt(xfrom(2*absolute_m + 3, limbs));
current_p = smultiply_x(previous_p, xmultiply(factor, cosine_theta));
current_d = smultiply_x(sadd( ...
    smultiply_x(previous_p, xscale(sine_theta, -1)), ...
    smultiply_x(previous_d, cosine_theta)), factor);
p{absolute_m + 2} = current_p; d{absolute_m + 2} = current_d;
for n = (absolute_m + 2):N
    nn = xfrom(n, limbs); mm = xfrom(absolute_m, limbs);
    nn2 = xmultiply(nn, nn); mm2 = xmultiply(mm, mm);
    a = xsqrt(xdivide(xsubtract(xscale(nn2, 4), xfrom(1, limbs)), ...
        xsubtract(nn2, mm2)));
    nm1 = xfrom(n - 1, limbs);
    b = xsqrt(xdivide(xmultiply(xfrom(2*n + 1, limbs), ...
        xsubtract(xmultiply(nm1, nm1), mm2)), ...
        xmultiply(xfrom(2*n - 3, limbs), xsubtract(nn2, mm2))));
    next_p = ssubtract(smultiply_x(current_p, ...
        xmultiply(a, cosine_theta)), smultiply_x(previous_p, b));
    next_d = ssubtract(smultiply_x(sadd( ...
        smultiply_x(current_p, xscale(sine_theta, -1)), ...
        smultiply_x(current_d, cosine_theta)), a), ...
        smultiply_x(previous_d, b));
    previous_p = current_p; previous_d = current_d;
    current_p = next_p; current_d = next_d;
    p{n + 1} = current_p; d{n + 1} = current_d;
end
end

function value = alpha_value(n, m, limbs)
value = xdivide(xfrom(1, limbs), xsqrt(xmultiply( ...
    xscale(xconstant_pi(limbs), 2), xfrom(n*(n + 1), limbs))));
if m > 0 && mod(m, 2) ~= 0, value = xscale(value, -1); end
end

function payload = precision_payload(input, precision, bits, limbs, Q1, Q2)
payload = struct('format_id', 'drd_local_hansen_q_binary_limb_v1', ...
    'precision', precision, 'precision_bits', bits, ...
    'component_count', limbs, 'storage', 'active_m', ...
    'order_N', input.N, 'm_values', input.internal_m, ...
    'Q1', pack_values(Q1, limbs, precision, bits), ...
    'Q2', pack_values(Q2, limbs, precision, bits), ...
    'coefficient_convention', ...
    'power_normalized_hansen_Q_smn_c1_regular_bessel_j');
end

function payload = pack_values(values, limbs, precision, bits)
[rows, columns] = size(values);
real_limb = zeros(rows, columns, limbs); imag_limb = real_limb;
real_exponent2 = zeros(rows, columns, limbs, 'int64');
imag_exponent2 = real_exponent2;
for row = 1:rows
    for column = 1:columns
        value = values{row, column};
        real_limb(row, column, :) = reshape(value.r.m, 1, 1, limbs);
        imag_limb(row, column, :) = reshape(value.i.m, 1, 1, limbs);
        real_exponent2(row, column, :) = int64(value.r.e);
        imag_exponent2(row, column, :) = int64(value.i.e);
    end
end
payload = struct('format_id', 'drd_binary_limb_complex_v1', ...
    'precision', precision, 'precision_bits', bits, ...
    'component_count', limbs, 'real_limb', real_limb, ...
    'real_exponent2', real_exponent2, 'imag_limb', imag_limb, ...
    'imag_exponent2', imag_exponent2);
end

function output = visible_matrix(values)
output = complex(zeros(size(values)));
for index = 1:numel(values), output(index) = capprox(values{index}); end
end

function values = zero_complex_matrix(rows, columns, limbs)
values = cell(rows, columns);
for index = 1:numel(values), values{index} = czero(limbs); end
end

function value = complex_integer_power(base, exponent, limbs)
if exponent < 0
    base.i = snegate(base.i); exponent = -exponent;
end
value = cfrom_xy(xfrom(1, limbs), xzero(limbs));
while exponent > 0
    if mod(exponent, 2) ~= 0, value = cmultiply(value, base); end
    base = cmultiply(base, base); exponent = floor(exponent/2);
end
end

function value = czero(limbs), value = cfrom_sr(szero(limbs), szero(limbs)); end
function value = cfrom_complex(input, limbs)
value = cfrom_xy(xfrom(real(input), limbs), xfrom(imag(input), limbs));
end
function value = cfrom_xy(real_value, imag_value)
value = cfrom_sr(sfrom_x(real_value), sfrom_x(imag_value));
end
function value = cfrom_sr(real_value, imag_value)
value = struct('r', real_value, 'i', imag_value);
end
function value = cadd(a, b), value = cfrom_sr(sadd(a.r,b.r),sadd(a.i,b.i)); end
function value = cnegate(a), value = cfrom_sr(snegate(a.r),snegate(a.i)); end
function value = cmultiply(a, b)
value = cfrom_sr(ssubtract(smultiply(a.r,b.r),smultiply(a.i,b.i)), ...
    sadd(smultiply(a.r,b.i),smultiply(a.i,b.r)));
end
function value = cmultiply_sr(a, b)
value = cfrom_sr(smultiply(a.r,b),smultiply(a.i,b));
end
function value = cmultiply_x(a, b)
value = cfrom_sr(smultiply_x(a.r,b),smultiply_x(a.i,b));
end
function value = capprox(a), value = complex(sapprox(a.r),sapprox(a.i)); end

function value = szero(limbs), value = struct('m',xzero(limbs),'e',0); end
function value = sfrom_x(input), value = snormalize(input,0); end
function value = snormalize(mantissa, exponent)
value = struct('m',mantissa,'e',exponent);
active = find(mantissa ~= 0, 1, 'first');
if isempty(active), value.m(:)=0; value.e=0; return; end
[~,shift] = log2(abs(mantissa(active)));
value.m = pow2(value.m,-shift); value.e = value.e + shift;
end
function value = sadd(a,b)
if all(a.m==0), value=b; return; end
if all(b.m==0), value=a; return; end
if a.e < b.e, temporary=a; a=b; b=temporary; end
difference=a.e-b.e;
if difference > 53*numel(a.m)+4, value=a; return; end
value=snormalize(real_accumulate([a.m,pow2(b.m,-difference)],numel(a.m)),a.e);
end
function value = snegate(a), value=a; value.m=-value.m; end
function value = ssubtract(a,b), value=sadd(a,snegate(b)); end
function value = smultiply(a,b)
if all(a.m==0)||all(b.m==0), value=szero(numel(a.m)); return; end
value=snormalize(real_multiply(a.m,b.m,numel(a.m)),a.e+b.e);
end
function value = smultiply_x(a,b)
if all(a.m==0)||all(b==0), value=szero(numel(a.m)); return; end
value=snormalize(real_multiply(a.m,b,numel(a.m)),a.e);
end
function value = sdivide(a,b)
if all(b.m==0), error('local_spherical_transfer:ExpansionDivide','Zero denominator.'); end
value=snormalize(real_divide(a.m,b.m,numel(a.m)),a.e-b.e);
end
function value = sdivide_x(a,b)
if all(b==0), error('local_spherical_transfer:ExpansionDivide','Zero denominator.'); end
value=snormalize(real_divide(a.m,b,numel(a.m)),a.e);
end
function value = sapprox(a), value=pow2(sum(a.m),a.e); end

function value = xfrom(input, limbs), value=zeros(1,limbs); value(1)=double(input); end
function value = xzero(limbs), value=zeros(1,limbs); end
function value = xconstant_pi(limbs)
parts=[3.141592653589793116e+00,1.224646799147353207e-16, ...
    -2.994769809718339666e-33,1.112454220863365282e-49];
value=parts(1:limbs);
end
function value = xadd(a,b), value=real_accumulate([a,b],numel(a)); end
function value = xsubtract(a,b), value=xadd(a,-b); end
function value = xscale(a,b), value=real_multiply(a,xfrom(b,numel(a)),numel(a)); end
function value = xmultiply(a,b), value=real_multiply(a,b,numel(a)); end
function value = xdivide(a,b)
if all(b==0), error('local_spherical_transfer:ExpansionDivide','Zero denominator.'); end
value=real_divide(a,b,numel(a));
end
function value = xsqrt(a)
if xapprox(a)<0, error('local_spherical_transfer:ExpansionSqrt','Negative input.'); end
value=real_sqrt(a,numel(a));
end
function [sine_value,cosine_value] = xsincos(angle)
limbs=numel(angle); half_pi=xscale(xconstant_pi(limbs),0.5);
quadrant=round(xapprox(angle)/(pi/2));
remainder=xsubtract(angle,xscale(half_pi,quadrant));
square=xmultiply(remainder,remainder); sine_term=remainder;
cosine_term=xfrom(1,limbs); sine_value=sine_term; cosine_value=cosine_term;
for order=1:(18+12*limbs)
    sine_term=-xdivide(xmultiply(sine_term,square), ...
        xfrom((2*order)*(2*order+1),limbs));
    cosine_term=-xdivide(xmultiply(cosine_term,square), ...
        xfrom((2*order-1)*(2*order),limbs));
    sine_value=xadd(sine_value,sine_term);
    cosine_value=xadd(cosine_value,cosine_term);
end
switch mod(quadrant,4)
    case 1
        temporary=sine_value; sine_value=cosine_value; cosine_value=-temporary;
    case 2
        sine_value=-sine_value; cosine_value=-cosine_value;
    case 3
        temporary=sine_value; sine_value=-cosine_value; cosine_value=temporary;
end
end
function value = xapprox(input), value=sum(input); end

function output = real_multiply(first,second,limbs)
terms=zeros(1,2*limbs*limbs); term=0;
for i=1:limbs
    for j=1:limbs
        [product,residual]=two_product(first(i),second(j));
        term=term+1; terms(term)=product; term=term+1; terms(term)=residual;
    end
end
output=real_accumulate(terms,limbs);
end
function output = real_accumulate(terms,limbs)
output=zeros(1,limbs);
for term=terms
    residual=term;
    for index=1:limbs, [output(index),residual]=two_sum(output(index),residual); end
end
for pass=1:2
    for index=1:(limbs-1)
        [output(index),output(index+1)]=two_sum(output(index),output(index+1));
    end
end
end
function output = real_divide(numerator,denominator,limbs)
output=zeros(1,limbs); residual=numerator;
for iteration=1:limbs
    term=residual(1)/denominator(1);
    output=real_accumulate([output,term],limbs);
    residual=real_accumulate([residual,-real_multiply(denominator, ...
        [term,zeros(1,limbs-1)],limbs)],limbs);
end
end
function output = real_sqrt(input,limbs)
if all(input==0), output=zeros(1,limbs); return; end
output=[sqrt(sum(input)),zeros(1,limbs-1)];
for iteration=1:(limbs+2)
    output=real_multiply(real_accumulate([output, ...
        real_divide(input,output,limbs)],limbs), ...
        [0.5,zeros(1,limbs-1)],limbs);
end
end
function [product,error_value] = two_product(first,second)
product=first*second; splitter=134217729;
first_split=splitter*first; first_high=first_split-(first_split-first);
first_low=first-first_high; second_split=splitter*second;
second_high=second_split-(second_split-second); second_low=second-second_high;
error_value=((first_high*second_high-product)+first_high*second_low+ ...
    first_low*second_high)+first_low*second_low;
end
function [sum_value,error_value] = two_sum(first,second)
sum_value=first+second; second_virtual=sum_value-first;
first_virtual=sum_value-second_virtual;
error_value=(first-first_virtual)+(second-second_virtual);
end

function value = option(input,name,fallback)
value=fallback;
if isstruct(input)&&isfield(input,name)&&~isempty(input.(name)), value=input.(name); end
end
function p = precise_point(w,row,target,limbs)
ns = w(1); count = ns; start = 0;
if target, count=w(2); start=7*ns+12; end
p = cell(1,3);
for c=1:3
    p{c}=ssubtract(physical_real(w,start+row+count*(c-1),limbs), ...
        physical_real(w,7*ns+c,limbs));
end
end
function j = precise_current(w,row,c,limbs)
j=drd_local.core.local_current_transport('read',w,3*w(1)+row+w(1)*(c-1),limbs);
j.i.m=w(5)*j.i.m;
end
function value = physical_real(w,slot,limbs)
value=drd_local.core.local_current_transport('read',w,slot,limbs); value=value.r;
end
function value = ssqrt(a)
half=floor(a.e/2);
value=snormalize(xsqrt(pow2(a.m,a.e-2*half)),half);
end
function value = sunscale(a)
value=pow2(a.m,a.e);
if any(~isfinite(value)) || (any(a.m) && ~any(value))
    error('current_transport:DimensionlessRange','Dimensionless argument exceeds expansion range.');
end
end
