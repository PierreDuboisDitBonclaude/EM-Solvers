function [P, D, V, scaled, diagnostics] = ...
        high_order_associated_legendre_double_double( ...
        m_values, n_values, theta)
%HIGH_ORDER_ASSOCIATED_LEGENDRE_DOUBLE_DOUBLE Scaled double-double basis.
%   [P,D,V,SCALED,INFO] = HIGH_ORDER_ASSOCIATED_LEGENDRE_DOUBLE_DOUBLE(...)
%   evaluates the Hansen-normalized associated Legendre basis without the
%   Condon-Shortley phase. Every recurrence value has a non-overlapping
%   FP64 high/low mantissa pair and an independent base-2 exponent.
%
%   Addition and multiplication use error-free transformations. Division
%   and square root use double-double refinement. Sin(theta) and cos(theta)
%   are evaluated by double-double range reduction and Taylor series, so
%   the recurrence is not seeded by ordinary FP64 transcendental results.
%
%   This file is standalone and does not call or modify any solver.

m_values = double(m_values(:));
n_values = double(n_values(:).');
theta = double(theta(:).');
validate_inputs(m_values, n_values, theta);

shape = [numel(m_values), numel(n_values), numel(theta)];
P = zeros(shape);
D = zeros(shape);
V = zeros(shape);
p_hi = zeros(shape); p_lo = zeros(shape); p_exponent2 = zeros(shape);
d_hi = zeros(shape); d_lo = zeros(shape); d_exponent2 = zeros(shape);
v_hi = zeros(shape); v_lo = zeros(shape); v_exponent2 = zeros(shape);

maximum_n = max(n_values);
unique_m = unique(abs(m_values(:).'));
converted_underflows = 0;
converted_overflows = 0;
minimum_exponent2 = Inf;
maximum_exponent2 = -Inf;

for point = 1:numel(theta)
    [sine_hi, sine_lo, cosine_hi, cosine_lo, at_pole] = ...
        dd_sincos_polar(theta(point));
    for absolute_m = unique_m
        if absolute_m > maximum_n
            continue;
        end
        [ph, pl, pe, dh, dl, de] = recurrence_row( ...
            absolute_m, maximum_n, sine_hi, sine_lo, ...
            cosine_hi, cosine_lo, at_pole);
        internal_exponents = [pe(ph ~= 0), de(dh ~= 0)];
        if ~isempty(internal_exponents)
            minimum_exponent2 = min(minimum_exponent2, ...
                min(internal_exponents));
            maximum_exponent2 = max(maximum_exponent2, ...
                max(internal_exponents));
        end

        rows = find(abs(m_values) == absolute_m);
        valid = n_values >= absolute_m;
        columns = n_values(valid) + 1;
        for row = rows(:).'
            [vh, vl, ve] = polar_component( ...
                ph(columns), pl(columns), pe(columns), ...
                dh(columns), dl(columns), de(columns), ...
                m_values(row), sine_hi, sine_lo, ...
                cosine_hi, cosine_lo, at_pole);
            [p_values, pu, po] = scaled_dd_to_double( ...
                ph(columns), pl(columns), pe(columns));
            [d_values, du, do_] = scaled_dd_to_double( ...
                dh(columns), dl(columns), de(columns));
            [v_values, vu, vo] = scaled_dd_to_double(vh, vl, ve);

            P(row, valid, point) = p_values;
            D(row, valid, point) = d_values;
            V(row, valid, point) = v_values;
            p_hi(row, valid, point) = ph(columns);
            p_lo(row, valid, point) = pl(columns);
            p_exponent2(row, valid, point) = pe(columns);
            d_hi(row, valid, point) = dh(columns);
            d_lo(row, valid, point) = dl(columns);
            d_exponent2(row, valid, point) = de(columns);
            v_hi(row, valid, point) = vh;
            v_lo(row, valid, point) = vl;
            v_exponent2(row, valid, point) = ve;
            converted_underflows = converted_underflows + pu + du + vu;
            converted_overflows = converted_overflows + po + do_ + vo;
        end
    end
end

if isinf(minimum_exponent2)
    minimum_exponent2 = 0;
    maximum_exponent2 = 0;
end
scaled = struct( ...
    'schema_version', 1, ...
    'basis', 'base_2_double_double_mantissa_exponent', ...
    'normalization', ...
        'Hansen fully normalized without Condon-Shortley phase', ...
    'P_hi', p_hi, 'P_lo', p_lo, 'P_exponent2', p_exponent2, ...
    'D_hi', d_hi, 'D_lo', d_lo, 'D_exponent2', d_exponent2, ...
    'V_hi', v_hi, 'V_lo', v_lo, 'V_exponent2', v_exponent2);
diagnostics = struct( ...
    'algorithm', 'fully_scaled_double_double_legendre_recurrence', ...
    'arithmetic', 'double_double_mantissa_with_base_2_exponent', ...
    'nominal_significand_bits', 106, ...
    'maximum_degree', maximum_n, ...
    'minimum_exponent2', minimum_exponent2, ...
    'maximum_exponent2', maximum_exponent2, ...
    'converted_underflows', converted_underflows, ...
    'converted_overflows', converted_overflows, ...
    'solver_independent', true);
end

function validate_inputs(m_values, n_values, theta)
if isempty(m_values) || any(~isfinite(m_values)) || ...
        any(m_values ~= round(m_values))
    error('high_order_associated_legendre_double_double:Order', ...
        'm_values must contain finite integer orders.');
end
if isempty(n_values) || any(~isfinite(n_values)) || ...
        any(n_values < 0) || any(n_values ~= round(n_values))
    error('high_order_associated_legendre_double_double:Degree', ...
        'n_values must contain nonnegative integer degrees.');
end
if isempty(theta) || any(~isfinite(theta)) || ...
        any(theta < 0) || any(theta > pi)
    error('high_order_associated_legendre_double_double:Theta', ...
        'theta must lie between 0 and pi radians.');
end
end

function [ph, pl, pe, dh, dl, de] = recurrence_row( ...
        m, maximum_n, sh, sl, ch, cl, at_pole)
ph = zeros(1, maximum_n + 1);
pl = zeros(1, maximum_n + 1);
pe = zeros(1, maximum_n + 1);
dh = zeros(1, maximum_n + 1);
dl = zeros(1, maximum_n + 1);
de = zeros(1, maximum_n + 1);

[half_hi, half_lo] = dd_div(1, 0, 2, 0);
[root_half_hi, root_half_lo] = dd_sqrt(half_hi, half_lo);
[diagonal_hi, diagonal_lo, diagonal_exponent] = ...
    scaled_dd_normalize(root_half_hi, root_half_lo, 0);

if m == 0
    ph(1) = diagonal_hi;
    pl(1) = diagonal_lo;
    pe(1) = diagonal_exponent;
else
    derivative_hi = 0;
    derivative_lo = 0;
    derivative_exponent = 0;
    for order = 1:m
        [factor_hi, factor_lo] = dd_sqrt_ratio( ...
            2*order + 1, 0, 2*order, 0);
        if at_pole
            [first_hi, first_lo, first_exponent] = scaled_dd_mul_dd( ...
                diagonal_hi, diagonal_lo, diagonal_exponent, ch, cl);
            [second_hi, second_lo, second_exponent] = scaled_dd_mul_dd( ...
                derivative_hi, derivative_lo, derivative_exponent, sh, sl);
            [derivative_hi, derivative_lo, derivative_exponent] = ...
                scaled_dd_add(first_hi, first_lo, first_exponent, ...
                second_hi, second_lo, second_exponent);
            [derivative_hi, derivative_lo, derivative_exponent] = ...
                scaled_dd_mul_dd(derivative_hi, derivative_lo, ...
                derivative_exponent, factor_hi, factor_lo);
        end
        [step_hi, step_lo] = dd_mul(factor_hi, factor_lo, sh, sl);
        [diagonal_hi, diagonal_lo, diagonal_exponent] = ...
            scaled_dd_mul_dd(diagonal_hi, diagonal_lo, ...
            diagonal_exponent, step_hi, step_lo);
    end
    if ~at_pole
        [ratio_hi, ratio_lo] = dd_div(ch, cl, sh, sl);
        [ratio_hi, ratio_lo] = dd_mul(ratio_hi, ratio_lo, m, 0);
        [derivative_hi, derivative_lo, derivative_exponent] = ...
            scaled_dd_mul_dd(diagonal_hi, diagonal_lo, ...
            diagonal_exponent, ratio_hi, ratio_lo);
    end
    ph(m + 1) = diagonal_hi;
    pl(m + 1) = diagonal_lo;
    pe(m + 1) = diagonal_exponent;
    dh(m + 1) = derivative_hi;
    dl(m + 1) = derivative_lo;
    de(m + 1) = derivative_exponent;
end

if m < maximum_n
    [factor_hi, factor_lo] = dd_sqrt(2*m + 3, 0);
    [coefficient_hi, coefficient_lo] = dd_mul( ...
        factor_hi, factor_lo, ch, cl);
    [ph(m + 2), pl(m + 2), pe(m + 2)] = scaled_dd_mul_dd( ...
        ph(m + 1), pl(m + 1), pe(m + 1), ...
        coefficient_hi, coefficient_lo);

    [first_hi, first_lo, first_exponent] = scaled_dd_mul_dd( ...
        ph(m + 1), pl(m + 1), pe(m + 1), -sh, -sl);
    [second_hi, second_lo, second_exponent] = scaled_dd_mul_dd( ...
        dh(m + 1), dl(m + 1), de(m + 1), ch, cl);
    [middle_hi, middle_lo, middle_exponent] = scaled_dd_add( ...
        first_hi, first_lo, first_exponent, ...
        second_hi, second_lo, second_exponent);
    [dh(m + 2), dl(m + 2), de(m + 2)] = scaled_dd_mul_dd( ...
        middle_hi, middle_lo, middle_exponent, factor_hi, factor_lo);
end

for n = m + 2:maximum_n
    numerator_a = 4*n^2 - 1;
    denominator_a = n^2 - m^2;
    [a_hi, a_lo] = dd_sqrt_ratio( ...
        numerator_a, 0, denominator_a, 0);
    [numerator_b_hi, numerator_b_lo] = dd_mul( ...
        2*n + 1, 0, (n - 1)^2 - m^2, 0);
    [denominator_b_hi, denominator_b_lo] = dd_mul( ...
        2*n - 3, 0, n^2 - m^2, 0);
    [b_hi, b_lo] = dd_sqrt_ratio( ...
        numerator_b_hi, numerator_b_lo, ...
        denominator_b_hi, denominator_b_lo);

    [ax_hi, ax_lo] = dd_mul(a_hi, a_lo, ch, cl);
    [first_hi, first_lo, first_exponent] = scaled_dd_mul_dd( ...
        ph(n), pl(n), pe(n), ax_hi, ax_lo);
    [second_hi, second_lo, second_exponent] = scaled_dd_mul_dd( ...
        ph(n - 1), pl(n - 1), pe(n - 1), -b_hi, -b_lo);
    [ph(n + 1), pl(n + 1), pe(n + 1)] = scaled_dd_add( ...
        first_hi, first_lo, first_exponent, ...
        second_hi, second_lo, second_exponent);

    [first_hi, first_lo, first_exponent] = scaled_dd_mul_dd( ...
        ph(n), pl(n), pe(n), -sh, -sl);
    [second_hi, second_lo, second_exponent] = scaled_dd_mul_dd( ...
        dh(n), dl(n), de(n), ch, cl);
    [middle_hi, middle_lo, middle_exponent] = scaled_dd_add( ...
        first_hi, first_lo, first_exponent, ...
        second_hi, second_lo, second_exponent);
    [first_hi, first_lo, first_exponent] = scaled_dd_mul_dd( ...
        middle_hi, middle_lo, middle_exponent, a_hi, a_lo);
    [second_hi, second_lo, second_exponent] = scaled_dd_mul_dd( ...
        dh(n - 1), dl(n - 1), de(n - 1), -b_hi, -b_lo);
    [dh(n + 1), dl(n + 1), de(n + 1)] = scaled_dd_add( ...
        first_hi, first_lo, first_exponent, ...
        second_hi, second_lo, second_exponent);
end
end

function [vh, vl, ve] = polar_component( ...
        ph, pl, pe, dh, dl, de, m, sh, sl, ch, cl, at_pole)
vh = zeros(size(ph));
vl = zeros(size(pl));
ve = zeros(size(pe));
if m == 0
    return;
end
if at_pole
    [factor_hi, factor_lo] = dd_mul(m, 0, ch, cl);
else
    [factor_hi, factor_lo] = dd_div(m, 0, sh, sl);
end
for index = 1:numel(ph)
    if at_pole
        [vh(index), vl(index), ve(index)] = scaled_dd_mul_dd( ...
            dh(index), dl(index), de(index), factor_hi, factor_lo);
    else
        [vh(index), vl(index), ve(index)] = scaled_dd_mul_dd( ...
            ph(index), pl(index), pe(index), factor_hi, factor_lo);
    end
end
end

function [sine_hi, sine_lo, cosine_hi, cosine_lo, at_pole] = ...
        dd_sincos_polar(theta)
pole_tolerance = 32*eps;
if theta <= pole_tolerance
    sine_hi = 0; sine_lo = 0;
    cosine_hi = 1; cosine_lo = 0;
    at_pole = true;
    return;
elseif abs(theta - pi) <= pole_tolerance
    sine_hi = 0; sine_lo = 0;
    cosine_hi = -1; cosine_lo = 0;
    at_pole = true;
    return;
end
at_pole = false;
half_pi_hi = 1.5707963267948966;
half_pi_lo = 6.1232339957367660359e-17;
quadrant = round(theta/half_pi_hi);
[multiple_hi, multiple_lo] = dd_mul( ...
    half_pi_hi, half_pi_lo, quadrant, 0);
[reduced_hi, reduced_lo] = dd_sub(theta, 0, multiple_hi, multiple_lo);
[sine_reduced_hi, sine_reduced_lo, ...
    cosine_reduced_hi, cosine_reduced_lo] = ...
    dd_sincos_taylor(reduced_hi, reduced_lo);
switch mod(quadrant, 4)
    case 0
        sine_hi = sine_reduced_hi; sine_lo = sine_reduced_lo;
        cosine_hi = cosine_reduced_hi; cosine_lo = cosine_reduced_lo;
    case 1
        sine_hi = cosine_reduced_hi; sine_lo = cosine_reduced_lo;
        cosine_hi = -sine_reduced_hi; cosine_lo = -sine_reduced_lo;
    case 2
        sine_hi = -sine_reduced_hi; sine_lo = -sine_reduced_lo;
        cosine_hi = -cosine_reduced_hi; cosine_lo = -cosine_reduced_lo;
    otherwise
        sine_hi = -cosine_reduced_hi; sine_lo = -cosine_reduced_lo;
        cosine_hi = sine_reduced_hi; cosine_lo = sine_reduced_lo;
end
end

function [sine_hi, sine_lo, cosine_hi, cosine_lo] = ...
        dd_sincos_taylor(x_hi, x_lo)
[x2_hi, x2_lo] = dd_mul(x_hi, x_lo, x_hi, x_lo);
sine_hi = x_hi; sine_lo = x_lo;
sine_term_hi = x_hi; sine_term_lo = x_lo;
cosine_hi = 1; cosine_lo = 0;
cosine_term_hi = 1; cosine_term_lo = 0;
for order = 1:22
    [sine_term_hi, sine_term_lo] = dd_mul( ...
        sine_term_hi, sine_term_lo, -x2_hi, -x2_lo);
    [sine_term_hi, sine_term_lo] = dd_div( ...
        sine_term_hi, sine_term_lo, ...
        (2*order)*(2*order + 1), 0);
    [sine_hi, sine_lo] = dd_add( ...
        sine_hi, sine_lo, sine_term_hi, sine_term_lo);

    [cosine_term_hi, cosine_term_lo] = dd_mul( ...
        cosine_term_hi, cosine_term_lo, -x2_hi, -x2_lo);
    [cosine_term_hi, cosine_term_lo] = dd_div( ...
        cosine_term_hi, cosine_term_lo, ...
        (2*order - 1)*(2*order), 0);
    [cosine_hi, cosine_lo] = dd_add( ...
        cosine_hi, cosine_lo, cosine_term_hi, cosine_term_lo);
end
end

function [root_hi, root_lo] = dd_sqrt_ratio(nh, nl, dh, dl)
[ratio_hi, ratio_lo] = dd_div(nh, nl, dh, dl);
[root_hi, root_lo] = dd_sqrt(ratio_hi, ratio_lo);
end

function [root_hi, root_lo] = dd_sqrt(value_hi, value_lo)
if value_hi == 0 && value_lo == 0
    root_hi = 0;
    root_lo = 0;
    return;
elseif value_hi < 0
    root_hi = NaN;
    root_lo = NaN;
    return;
end
root_hi = sqrt(value_hi);
root_lo = 0;
for iteration = 1:2
    [square_hi, square_lo] = dd_mul( ...
        root_hi, root_lo, root_hi, root_lo);
    [residual_hi, residual_lo] = dd_sub( ...
        value_hi, value_lo, square_hi, square_lo);
    [denominator_hi, denominator_lo] = dd_mul( ...
        root_hi, root_lo, 2, 0);
    [correction_hi, correction_lo] = dd_div( ...
        residual_hi, residual_lo, denominator_hi, denominator_lo);
    [root_hi, root_lo] = dd_add( ...
        root_hi, root_lo, correction_hi, correction_lo);
end
end

function [quotient_hi, quotient_lo] = dd_div(ah, al, bh, bl)
if bh == 0 && bl == 0
    quotient_hi = sign(ah)*Inf;
    quotient_lo = 0;
    return;
end
q1 = ah/bh;
[product_hi, product_lo] = dd_mul(bh, bl, q1, 0);
[residual_hi, residual_lo] = dd_sub(ah, al, product_hi, product_lo);
q2 = (residual_hi + residual_lo)/bh;
[product_hi, product_lo] = dd_mul(bh, bl, q2, 0);
[residual_hi, residual_lo] = dd_sub( ...
    residual_hi, residual_lo, product_hi, product_lo);
q3 = (residual_hi + residual_lo)/bh;
[quotient_hi, quotient_lo] = dd_add(q1, 0, q2, 0);
[quotient_hi, quotient_lo] = dd_add( ...
    quotient_hi, quotient_lo, q3, 0);
end

function [product_hi, product_lo] = dd_mul(ah, al, bh, bl)
[product_hi, product_lo] = two_product(ah, bh);
product_lo = product_lo + ah*bl + al*bh;
[product_hi, product_lo] = quick_two_sum(product_hi, product_lo);
product_lo = product_lo + al*bl;
[product_hi, product_lo] = quick_two_sum(product_hi, product_lo);
end

function [difference_hi, difference_lo] = dd_sub(ah, al, bh, bl)
[difference_hi, difference_lo] = dd_add(ah, al, -bh, -bl);
end

function [sum_hi, sum_lo] = dd_add(ah, al, bh, bl)
[s1, s2] = two_sum(ah, bh);
[t1, t2] = two_sum(al, bl);
s2 = s2 + t1;
[s1, s2] = quick_two_sum(s1, s2);
s2 = s2 + t2;
[sum_hi, sum_lo] = quick_two_sum(s1, s2);
end

function [product, error_value] = two_product(a, b)
product = a*b;
[a_hi, a_lo] = split_double(a);
[b_hi, b_lo] = split_double(b);
error_value = ((a_hi*b_hi - product) + a_hi*b_lo + ...
    a_lo*b_hi) + a_lo*b_lo;
end

function [high, low] = split_double(value)
splitter = 134217729;
temporary = splitter*value;
high = temporary - (temporary - value);
low = value - high;
end

function [sum_value, error_value] = two_sum(a, b)
sum_value = a + b;
temporary = sum_value - a;
error_value = (a - (sum_value - temporary)) + (b - temporary);
end

function [sum_value, error_value] = quick_two_sum(a, b)
sum_value = a + b;
error_value = b - (sum_value - a);
end

function [rh, rl, re] = scaled_dd_mul_dd(ah, al, ae, bh, bl)
if (ah == 0 && al == 0) || (bh == 0 && bl == 0)
    rh = 0; rl = 0; re = 0;
    return;
end
[rh, rl] = dd_mul(ah, al, bh, bl);
[rh, rl, re] = scaled_dd_normalize(rh, rl, ae);
end

function [rh, rl, re] = scaled_dd_add(ah, al, ae, bh, bl, be)
if ah == 0 && al == 0
    rh = bh; rl = bl; re = be;
    return;
elseif bh == 0 && bl == 0
    rh = ah; rl = al; re = ae;
    return;
end
re = max(ae, be);
shift_a = ae - re;
shift_b = be - re;
if shift_a < -110
    ah = 0; al = 0;
else
    ah = pow2(ah, shift_a); al = pow2(al, shift_a);
end
if shift_b < -110
    bh = 0; bl = 0;
else
    bh = pow2(bh, shift_b); bl = pow2(bl, shift_b);
end
[rh, rl] = dd_add(ah, al, bh, bl);
[rh, rl, re] = scaled_dd_normalize(rh, rl, re);
end

function [hi, lo, exponent2] = scaled_dd_normalize(hi, lo, exponent2)
[hi, lo] = dd_add(hi, 0, lo, 0);
if hi == 0
    if lo == 0
        exponent2 = 0;
        return;
    end
    hi = lo;
    lo = 0;
end
[~, shift] = log2(abs(hi));
hi = pow2(hi, -shift);
lo = pow2(lo, -shift);
exponent2 = exponent2 + shift;
[hi, lo] = quick_two_sum(hi, lo);
end

function [values, underflows, overflows] = ...
        scaled_dd_to_double(hi, lo, exponent2)
values = zeros(size(hi));
underflows = 0;
overflows = 0;
for index = 1:numel(hi)
    if hi(index) == 0 && lo(index) == 0
        continue;
    elseif exponent2(index) < -1073
        underflows = underflows + 1;
    elseif exponent2(index) > 1024
        values(index) = sign(hi(index))*Inf;
        overflows = overflows + 1;
    else
        values(index) = pow2(hi(index) + lo(index), exponent2(index));
    end
end
end
