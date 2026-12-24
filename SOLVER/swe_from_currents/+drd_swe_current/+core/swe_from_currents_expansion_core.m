function [Q1, Q2, detail] = swe_from_currents_expansion_core( ...
        N, phys, source, active_m, options)
%SWE_FROM_CURRENTS_EXPANSION_CORE Serial scaled/DD/QD Hansen analysis.
precision = lower(strtrim(char(options.precision)));
switch precision
    case 'fp64_scaled'
        limbs = 1;
        bits = 53;
    case 'double_double'
        limbs = 2;
        bits = 106;
    case 'quad_double'
        limbs = 4;
        bits = 212;
    case 'mpfr'
        error('swe_from_currents:ExpansionPrecision','MPFR requires native CPU, including adaptive spectra.');
    otherwise
        error('swe_from_currents:ExpansionPrecision', ...
            'The serial expansion projector does not support %s.', precision);
end

source.transport = options.current_transport;
N = double(N);
active_m = reshape(double(active_m), 1, []);
rings = group_rings(double(source.ring_id(:)));
mode_count = numel(active_m);
if isfield(options,'spectrum_only') && options.spectrum_only
    % Mode selection uses completed precise sums, never a rounded J FFT.
    values=cell(numel(rings),mode_count,3); largest=-Inf;
    for mi=1:mode_count
        for ri=1:numel(rings)
            % The signed Nyquist bin and periodic copies are not resolved.
            if 2*abs(active_m(mi)) >= numel(rings{ri}), continue; end
            [values{ri,mi,1},values{ri,mi,2},values{ri,mi,3}] = ...
                ring_spectrum(rings{ri},active_m(mi),source,[0,0,0],limbs);
            for ci=1:3
                v=values{ri,mi,ci};
                if any(v.r.m), largest=max(largest,v.r.e); end
                if any(v.i.m), largest=max(largest,v.i.e); end
            end
        end
    end
    Q1=zeros(mode_count,1); Q2=[]; detail=struct();
    if ~isfinite(largest), return; end
    for mi=1:mode_count
        for ri=1:numel(rings)
            if isempty(values{ri,mi,1}), continue; end
            for ci=1:3
                v=values{ri,mi,ci};
                Q1(mi)=Q1(mi)+pow2(sum(v.r.m),v.r.e-largest)^2+ ...
                    pow2(sum(v.i.m),v.i.e-largest)^2;
            end
        end
    end
    return;
end
Q1 = complex(zeros(mode_count, N));
Q2 = complex(zeros(mode_count, N));
Q1_values = cell(mode_count, N);
Q2_values = cell(mode_count, N);
started = tic;
for mode_index = 1:mode_count
    [first, second] = project_mode(N, active_m(mode_index), rings, ...
        source, phys, limbs);
    for n = 1:N
        Q1_values{mode_index, n} = first{n};
        Q2_values{mode_index, n} = second{n};
        Q1(mode_index, n) = capprox(first{n});
        Q2(mode_index, n) = capprox(second{n});
    end
end
detail = struct( ...
    'implementation', 'serial_mcode_scaled_hansen_projection', ...
    'backend', 'serial_mcode', 'precision', precision, ...
    'precision_bits', bits, 'component_count', limbs, ...
    'point_count', size(source.xyz_local_m, 1), ...
    'ring_count', numel(rings), 'mode_count', mode_count, ...
    'elapsed_seconds', toc(started), ...
    'mantissa_exponent_propagated', true, ...
    'parallel_execution', false, ...
    'Q1_precision', pack_values(Q1_values, limbs, precision, bits), ...
    'Q2_precision', pack_values(Q2_values, limbs, precision, bits));
end

function [first, second] = project_mode(N, m, rings, source, phys, limbs)
first = cell(1, N);
second = cell(1, N);
for n = 1:N
    first{n} = czero(limbs);
    second{n} = czero(limbs);
end
absolute_m = abs(m);
w = source.transport; tail = 7*w(1)+12;
k = physical_real(w,tail+1,limbs);
impedance = physical_real(w,tail+2,limbs);
center = double(source.center_local_xyz_m(:)).';
for ring_index = 1:numel(rings)
    if 2*absolute_m >= numel(rings{ring_index}), continue; end
    [jr, jt, jp, radius, sine_theta, cosine_theta] = ...
        ring_spectrum(rings{ring_index}, m, source, center, limbs);
    argument = sunscale(smultiply(k, radius));
    [radial, radial_two] = regular_radial(N, argument, limbs);
    [p_values, d_values] = angular_basis( ...
        N, absolute_m, sine_theta, cosine_theta, limbs);
    for n = max(1, absolute_m):N
        p = p_values{n + 1};
        d = d_values{n + 1};
        if any(sine_theta)
            v = smultiply_x(p, xdivide(xfrom(m, limbs), sine_theta));
        elseif absolute_m == 1
            pole_sign = m;
            if xapprox(cosine_theta) < 0, pole_sign = -pole_sign; end
            v = smultiply_x(d, xfrom(pole_sign, limbs));
        else
            v = szero(limbs);
        end
        beta = smultiply_x(radial{n}, xdivide( ...
            xfrom(n .* (n + 1), limbs), argument));
        minus_i = cfrom_xy(xzero(limbs), xfrom(-1, limbs));
        first_tangent = cadd(cmultiply( ...
            cmultiply_sr(jt, v), minus_i), ...
            cnegate(cmultiply_sr(jp, d)));
        first{n} = cadd(first{n}, ...
            cmultiply_sr(first_tangent, radial{n}));
        radial_current = cmultiply_sr(cmultiply_sr(jr, p), beta);
        second_tangent = cadd(cmultiply_sr(jt, d), ...
            cmultiply(cmultiply_sr(jp, v), minus_i));
        second{n} = cadd(second{n}, cadd(radial_current, ...
            cmultiply_sr(second_tangent, radial_two{n})));
    end
end
for n = max(1, absolute_m):N
    alpha = alpha_value(n, m, limbs);
    scale = smultiply_x(smultiply(k,ssqrt(impedance)),-alpha);
    first{n} = cmultiply_sr(first{n}, scale);
    second{n} = cmultiply_sr(second{n}, scale);
end
end

function [jr_sum, jt_sum, jp_sum, radius, sine_theta, cosine_theta] = ...
        ring_spectrum(rows, m, source, center, limbs)
jr_sum = czero(limbs);
jt_sum = czero(limbs);
jp_sum = czero(limbs);
radius = szero(limbs);
sine_theta = xzero(limbs);
cosine_theta = xfrom(1, limbs);
for row_index = 1:numel(rows)
    row = rows(row_index);
    w = source.transport; ns = w(1);
    coordinates = cell(1,3); currents = cell(1,3);
    for c = 1:3
        coordinates{c} = szero(limbs); currents{c} = czero(limbs);
        for j = 1:3
            rotation = drd_swe_current.core.swe_current_transport('real',w,7*ns+3+j+3*(c-1),limbs);
            relative = ssubtract(physical_real(w,row+ns*(j-1),limbs), ...
                physical_real(w,7*ns+j,limbs));
            coordinates{c} = sadd(coordinates{c},smultiply_x(relative,rotation));
            current = drd_swe_current.core.swe_current_transport('read',w,3*ns+row+ns*(j-1),limbs);
            current.i.m = w(5)*current.i.m;
            currents{c} = cadd(currents{c},cmultiply_x(current,rotation));
        end
    end
    x = coordinates{1}; y = coordinates{2}; z = coordinates{3};
    rho = ssqrt(sadd(smultiply(x,x),smultiply(y,y)));
    point_radius = ssqrt(sadd(smultiply(rho,rho),smultiply(z,z)));
    st = sunscale(sdivide(rho,point_radius));
    ct = sunscale(sdivide(z,point_radius));
    if ~any(rho.m)
        cp = xfrom(1, limbs);
        sp = xzero(limbs);
    else
        cp = sunscale(sdivide(x,rho));
        sp = sunscale(sdivide(y,rho));
    end
    if row_index == 1
        radius = point_radius;
        sine_theta = st;
        cosine_theta = ct;
    end
    jx = currents{1};
    jy = currents{2};
    jz = currents{3};
    jr = cadd(cadd(cmultiply_x(jx, xmultiply(st, cp)), ...
        cmultiply_x(jy, xmultiply(st, sp))), cmultiply_x(jz, ct));
    jt = cadd(cadd(cmultiply_x(jx, xmultiply(ct, cp)), ...
        cmultiply_x(jy, xmultiply(ct, sp))), ...
        cmultiply_x(jz, xscale(st, -1)));
    jp = cadd(cmultiply_x(jx, xscale(sp, -1)), cmultiply_x(jy, cp));
    phase = complex_integer_power( ...
        cfrom_xy(cp, xscale(sp, -1)), m, limbs);
    weight_value = drd_swe_current.core.swe_current_transport('read',w,6*ns+row,limbs);
    weight = weight_value.r;
    jr_sum = cadd(jr_sum, cmultiply_sr(cmultiply(jr, phase), weight));
    jt_sum = cadd(jt_sum, cmultiply_sr(cmultiply(jt, phase), weight));
    jp_sum = cadd(jp_sum, cmultiply_sr(cmultiply(jp, phase), weight));
end
end

function value = complex_integer_power(base, exponent, limbs)
if exponent < 0
    base.i = snegate(base.i);
    exponent = -exponent;
end
value = cfrom_xy(xfrom(1, limbs), xzero(limbs));
while exponent > 0
    if mod(exponent, 2) ~= 0, value = cmultiply(value, base); end
    base = cmultiply(base, base);
    exponent = floor(exponent ./ 2);
end
end

function [radial, radial_two] = regular_radial(N, argument, limbs)
highest = N + 1;
j = cell(1, highest + 1);
[sine_value, cosine_value] = xsincos(argument);
argument_squared = xmultiply(argument, argument);
j{1} = sfrom_x(xdivide(sine_value, argument));
j{2} = sfrom_x(xsubtract(xdivide(sine_value, argument_squared), ...
    xdivide(cosine_value, argument)));
if xapprox(argument) > N + 20
    for n = 1:(highest - 1)
        factor = xdivide(xfrom(2 .* n + 1, limbs), argument);
        j{n + 2} = ssubtract(smultiply_x(j{n + 1}, factor), j{n});
    end
else
    limit = highest + max(96,53*limbs+16);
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
radial = cell(1, N);
radial_two = cell(1, N);
for n = 1:N
    radial{n} = j{n + 1};
    numerator = ssubtract(smultiply_x(j{n}, xfrom(n + 1, limbs)), ...
        smultiply_x(j{n + 2}, xfrom(n, limbs)));
    radial_two{n} = sdivide_x(numerator, xfrom(2 .* n + 1, limbs));
end
end

function [p_values, d_values] = angular_basis( ...
        N, absolute_m, sine_theta, cosine_theta, limbs)
p_values = cell(1, N + 1);
d_values = cell(1, N + 1);
for index = 1:(N + 1)
    p_values{index} = szero(limbs);
    d_values{index} = szero(limbs);
end
previous_p = sfrom_x(xdivide(xfrom(1, limbs), xsqrt(xfrom(2, limbs))));
previous_d = szero(limbs);
for order = 1:absolute_m
    factor = xsqrt(xdivide(xfrom(2 .* order + 1, limbs), ...
        xfrom(2 .* order, limbs)));
    next_p = smultiply_x(previous_p, xmultiply(factor, sine_theta));
    next_d = smultiply_x(sadd(smultiply_x(previous_p, cosine_theta), ...
        smultiply_x(previous_d, sine_theta)), factor);
    previous_p = next_p;
    previous_d = next_d;
end
p_values{absolute_m + 1} = previous_p;
d_values{absolute_m + 1} = previous_d;
if absolute_m >= N, return; end
factor = xsqrt(xfrom(2 .* absolute_m + 3, limbs));
current_p = smultiply_x(previous_p, xmultiply(factor, cosine_theta));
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
    a = xsqrt(xdivide(xsubtract(xscale(nn_squared, 4), ...
        xfrom(1, limbs)), xsubtract(nn_squared, mm_squared)));
    nm1 = xfrom(n - 1, limbs);
    b = xsqrt(xdivide(xmultiply(xfrom(2 .* n + 1, limbs), ...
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

function value = alpha_value(n, m, limbs)
denominator = xsqrt(xmultiply(xscale(xconstant_pi(limbs), 2), ...
    xfrom(n .* (n + 1), limbs)));
value = xdivide(xfrom(1, limbs), denominator);
if m > 0 && mod(m, 2) ~= 0, value = xscale(value, -1); end
end

function rings = group_rings(ids)
unique_ids = unique(ids, 'stable');
rings = cell(numel(unique_ids), 1);
for index = 1:numel(unique_ids)
    rings{index} = find(ids == unique_ids(index));
end
end

function payload = pack_values(values, limbs, precision, bits)
[rows, columns] = size(values);
real_limb = zeros(rows, columns, limbs);
imag_limb = zeros(rows, columns, limbs);
real_exponent2 = zeros(rows, columns, limbs, 'int64');
imag_exponent2 = zeros(rows, columns, limbs, 'int64');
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

function value = capprox(input)
value = complex(sapprox(input.r),sapprox(input.i));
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
    error('swe_from_currents:ExpansionDivide', ...
        'Scaled denominator is zero.');
end
value = snormalize(real_divide(first.m, second.m, ...
    numel(first.m)), first.e - second.e);
end

function value = sdivide_x(input, divisor)
if all(divisor == 0)
    error('swe_from_currents:ExpansionDivide', ...
        'Expansion denominator is zero.');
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
    error('swe_from_currents:ExpansionDivide', ...
        'Expansion denominator is zero.');
end
value = real_divide(numerator, denominator, numel(numerator));
end

function value = xsqrt(input)
if xapprox(input) < 0
    error('swe_from_currents:ExpansionSqrt', ...
        'Negative real square-root input.');
end
value = real_sqrt(input, numel(input));
end

function [sine_value, cosine_value] = xsincos(angle)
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
    case 0, return;
    case 1
        temporary = sine_value;
        sine_value = cosine_value;
        cosine_value = -temporary;
    case 2
        sine_value = -sine_value;
        cosine_value = -cosine_value;
    otherwise
        temporary = sine_value;
        sine_value = -cosine_value;
        cosine_value = temporary;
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
function value = physical_real(w,slot,limbs)
value=drd_swe_current.core.swe_current_transport('read',w,slot,limbs); value=value.r;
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
