function [P, D, V, scaled, diagnostics] = ...
        high_order_associated_legendre_scaled(m_values, n_values, theta)
%HIGH_ORDER_ASSOCIATED_LEGENDRE_SCALED Fully scaled angular recurrence.
%   [P,D,V,SCALED,INFO] = HIGH_ORDER_ASSOCIATED_LEGENDRE_SCALED(M,N,THETA)
%   evaluates the Hansen-normalized associated Legendre basis without the
%   Condon-Shortley phase. P and D contain Pbar_n^|m|(cos(theta)) and its
%   theta derivative; V is m*P/sin(theta). Arrays are M-by-N-by-THETA.
%
%   Every recurrence value is carried as a base-2 mantissa and exponent.
%   SCALED therefore retains values even when their ordinary FP64 form
%   underflows or overflows. This standalone reference does not call or
%   modify a solver.

m_values = double(m_values(:));
n_values = double(n_values(:).');
theta = double(theta(:).');
validate_inputs(m_values, n_values, theta);

shape = [numel(m_values), numel(n_values), numel(theta)];
P = zeros(shape);
D = zeros(shape);
V = zeros(shape);
p_mantissa = zeros(shape);
p_exponent2 = zeros(shape);
d_mantissa = zeros(shape);
d_exponent2 = zeros(shape);
v_mantissa = zeros(shape);
v_exponent2 = zeros(shape);

maximum_n = max(n_values);
unique_m = unique(abs(m_values(:).'));
converted_underflows = 0;
converted_overflows = 0;
minimum_exponent2 = Inf;
maximum_exponent2 = -Inf;

for point = 1:numel(theta)
    x = cos(theta(point));
    sine_value = sin(theta(point));
    at_pole = abs(sine_value) <= 32*eps;
    for absolute_m = unique_m
        if absolute_m > maximum_n
            continue;
        end
        [pm, pe, dm, de] = recurrence_row( ...
            absolute_m, maximum_n, x, sine_value, at_pole);
        internal_exponents = [pe(pm ~= 0), de(dm ~= 0)];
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
            [vm, ve] = polar_component(pm(columns), pe(columns), ...
                dm(columns), de(columns), m_values(row), x, ...
                sine_value, at_pole);
            [p_values, pu, po] = scaled_to_double( ...
                pm(columns), pe(columns));
            [d_values, du, do_] = scaled_to_double( ...
                dm(columns), de(columns));
            [v_values, vu, vo] = scaled_to_double(vm, ve);

            P(row, valid, point) = p_values;
            D(row, valid, point) = d_values;
            V(row, valid, point) = v_values;
            p_mantissa(row, valid, point) = pm(columns);
            p_exponent2(row, valid, point) = pe(columns);
            d_mantissa(row, valid, point) = dm(columns);
            d_exponent2(row, valid, point) = de(columns);
            v_mantissa(row, valid, point) = vm;
            v_exponent2(row, valid, point) = ve;

            converted_underflows = converted_underflows + pu + du + vu;
            converted_overflows = converted_overflows + po + do_ + vo;
            active_exponents = [pe(columns(pm(columns) ~= 0)), ...
                de(columns(dm(columns) ~= 0)), ve(vm ~= 0)];
            if ~isempty(active_exponents)
                minimum_exponent2 = min(minimum_exponent2, ...
                    min(active_exponents));
                maximum_exponent2 = max(maximum_exponent2, ...
                    max(active_exponents));
            end
        end
    end
end

if isinf(minimum_exponent2)
    minimum_exponent2 = 0;
    maximum_exponent2 = 0;
end
scaled = struct( ...
    'schema_version', 1, ...
    'basis', 'base_2_mantissa_exponent', ...
    'normalization', ...
        'Hansen fully normalized without Condon-Shortley phase', ...
    'P_mantissa', p_mantissa, 'P_exponent2', p_exponent2, ...
    'D_mantissa', d_mantissa, 'D_exponent2', d_exponent2, ...
    'V_mantissa', v_mantissa, 'V_exponent2', v_exponent2);
diagnostics = struct( ...
    'algorithm', 'fully_scaled_fixed_order_legendre_recurrence', ...
    'arithmetic', 'fp64_mantissa_with_base_2_exponent', ...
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
    error('high_order_associated_legendre_scaled:Order', ...
        'm_values must contain finite integer orders.');
end
if isempty(n_values) || any(~isfinite(n_values)) || ...
        any(n_values < 0) || any(n_values ~= round(n_values))
    error('high_order_associated_legendre_scaled:Degree', ...
        'n_values must contain nonnegative integer degrees.');
end
if isempty(theta) || any(~isfinite(theta)) || ...
        any(theta < 0) || any(theta > pi)
    error('high_order_associated_legendre_scaled:Theta', ...
        'theta must lie between 0 and pi radians.');
end
end

function [pm, pe, dm, de] = recurrence_row(m, maximum_n, x, sine_value, at_pole)
pm = zeros(1, maximum_n + 1);
pe = zeros(1, maximum_n + 1);
dm = zeros(1, maximum_n + 1);
de = zeros(1, maximum_n + 1);

if m == 0
    [pm(1), pe(1)] = normalize_scaled(1/sqrt(2), 0);
else
    [diagonal_m, diagonal_e] = normalize_scaled(1/sqrt(2), 0);
    derivative_m = 0;
    derivative_e = 0;
    for order = 1:m
        factor = sqrt((2*order + 1)/(2*order));
        if at_pole
            [term_m, term_e] = multiply_scaled( ...
                diagonal_m, diagonal_e, x);
            [second_m, second_e] = multiply_scaled( ...
                derivative_m, derivative_e, sine_value);
            [derivative_m, derivative_e] = add_scaled( ...
                term_m, term_e, second_m, second_e);
            [derivative_m, derivative_e] = multiply_scaled( ...
                derivative_m, derivative_e, factor);
        end
        [diagonal_m, diagonal_e] = multiply_scaled( ...
            diagonal_m, diagonal_e, factor*sine_value);
    end
    if ~at_pole
        [derivative_m, derivative_e] = multiply_scaled( ...
            diagonal_m, diagonal_e, m*x/sine_value);
    end
    pm(m + 1) = diagonal_m;
    pe(m + 1) = diagonal_e;
    dm(m + 1) = derivative_m;
    de(m + 1) = derivative_e;
end

if m < maximum_n
    factor = sqrt(2*m + 3);
    [pm(m + 2), pe(m + 2)] = multiply_scaled( ...
        pm(m + 1), pe(m + 1), factor*x);
    [first_m, first_e] = multiply_scaled( ...
        pm(m + 1), pe(m + 1), -sine_value);
    [second_m, second_e] = multiply_scaled( ...
        dm(m + 1), de(m + 1), x);
    [dm(m + 2), de(m + 2)] = add_scaled( ...
        first_m, first_e, second_m, second_e);
    [dm(m + 2), de(m + 2)] = multiply_scaled( ...
        dm(m + 2), de(m + 2), factor);
end

for n = m + 2:maximum_n
    a = sqrt((4*n^2 - 1)/(n^2 - m^2));
    b = sqrt(((2*n + 1)*((n - 1)^2 - m^2))/ ...
        ((2*n - 3)*(n^2 - m^2)));
    [first_m, first_e] = multiply_scaled(pm(n), pe(n), a*x);
    [second_m, second_e] = multiply_scaled(pm(n - 1), pe(n - 1), -b);
    [pm(n + 1), pe(n + 1)] = add_scaled( ...
        first_m, first_e, second_m, second_e);

    [first_m, first_e] = multiply_scaled(pm(n), pe(n), -sine_value);
    [second_m, second_e] = multiply_scaled(dm(n), de(n), x);
    [middle_m, middle_e] = add_scaled( ...
        first_m, first_e, second_m, second_e);
    [first_m, first_e] = multiply_scaled(middle_m, middle_e, a);
    [second_m, second_e] = multiply_scaled(dm(n - 1), de(n - 1), -b);
    [dm(n + 1), de(n + 1)] = add_scaled( ...
        first_m, first_e, second_m, second_e);
end
end

function [vm, ve] = polar_component(pm, pe, dm, de, m, x, sine_value, at_pole)
vm = zeros(size(pm));
ve = zeros(size(pe));
if m == 0
    return;
end
for index = 1:numel(pm)
    if at_pole
        [vm(index), ve(index)] = multiply_scaled( ...
            dm(index), de(index), m*x);
    else
        [vm(index), ve(index)] = multiply_scaled( ...
            pm(index), pe(index), m/sine_value);
    end
end
end

function [mantissa, exponent2] = multiply_scaled(mantissa, exponent2, factor)
if mantissa == 0 || factor == 0
    mantissa = 0;
    exponent2 = 0;
    return;
end
[mantissa, exponent2] = normalize_scaled(mantissa*factor, exponent2);
end

function [mantissa, exponent2] = add_scaled(am, ae, bm, be)
if am == 0
    mantissa = bm;
    exponent2 = be;
    return;
elseif bm == 0
    mantissa = am;
    exponent2 = ae;
    return;
end
exponent2 = max(ae, be);
shift_a = ae - exponent2;
shift_b = be - exponent2;
if shift_a < -1074
    a = 0;
else
    a = pow2(am, shift_a);
end
if shift_b < -1074
    b = 0;
else
    b = pow2(bm, shift_b);
end
[mantissa, exponent2] = normalize_scaled(a + b, exponent2);
end

function [mantissa, exponent2] = normalize_scaled(mantissa, exponent2)
if mantissa == 0
    exponent2 = 0;
    return;
end
[fraction, shift] = log2(abs(mantissa));
mantissa = sign(mantissa)*fraction;
exponent2 = exponent2 + shift;
end

function [values, underflows, overflows] = scaled_to_double(mantissa, exponent2)
values = zeros(size(mantissa));
underflows = 0;
overflows = 0;
for index = 1:numel(mantissa)
    if mantissa(index) == 0
        continue;
    elseif exponent2(index) < -1073
        underflows = underflows + 1;
    elseif exponent2(index) > 1024
        values(index) = sign(mantissa(index))*Inf;
        overflows = overflows + 1;
    else
        values(index) = pow2(mantissa(index), exponent2(index));
    end
end
end
