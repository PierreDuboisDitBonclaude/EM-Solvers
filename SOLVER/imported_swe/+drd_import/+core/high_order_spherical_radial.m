function [value, radial_two, diagnostics, scaled_state] = ...
        high_order_spherical_radial(family, n_values, arguments, options)
%HIGH_ORDER_SPHERICAL_RADIAL Stable FP64 spherical radial functions.
%   [Z,Z2,INFO] = HIGH_ORDER_SPHERICAL_RADIAL(FAMILY,N,X) evaluates
%   spherical j_n, y_n, h_n^(1) or h_n^(2) for every order in N and every
%   positive real argument in X. FAMILY is 'j', 'y', 'h1' or 'h2'.
%
%   Z2 is the Hansen radial combination
%     ((n+1) z_(n-1) - n z_(n+1)) / (2n+1).
%   It is defined for n >= 1. The implementation uses scaled upward or
%   Miller recurrence where that is stable.  The dominant Neumann solution
%   is evaluated by a scaled upward recurrence for every argument; no
%   MATLAB/Octave Bessel implementation is used. There is no low-order mode
%   exposed to callers.

if nargin < 4 || isempty(options), options = struct(); end
family = lower(strtrim(char(family)));
if ~any(strcmp(family, {'j', 'y', 'h1', 'h2'}))
    error('high_order_spherical_radial:Family', ...
        'family must be j, y, h1 or h2.');
end
n_values = double(n_values(:).');
arguments = double(arguments(:));
if isempty(n_values) || any(~isfinite(n_values)) || ...
        any(n_values < 0) || any(n_values ~= round(n_values))
    error('high_order_spherical_radial:Order', ...
        'n_values must contain nonnegative integer orders.');
end
if isempty(arguments) || any(~isfinite(arguments)) || any(arguments <= 0)
    error('high_order_spherical_radial:Argument', ...
        'arguments must contain positive finite real values.');
end
extra = option_value(options, 'miller_extra', 96);
if ~isscalar(extra) || ~isfinite(extra) || extra < 32
    error('high_order_spherical_radial:Options', ...
        'options.miller_extra must be a finite scalar >= 32.');
end
want_scaled_state = nargout >= 4 || ...
    logical_option(options, 'return_scaled_state', false);

last = max(n_values) + 1;
need_j = any(strcmp(family, {'j', 'h1', 'h2'}));
need_y = any(strcmp(family, {'y', 'h1', 'h2'}));
j_all = zeros(numel(arguments), last + 1);
y_all = zeros(numel(arguments), last + 1);
method = cell(numel(arguments), 1);
underflow_count = zeros(numel(arguments), 1);
overflow_count = zeros(numel(arguments), 1);
maximum_residual = zeros(numel(arguments), 1);
if want_scaled_state
    j_mantissa = zeros(numel(arguments), last + 1);
    j_exponent2 = zeros(numel(arguments), last + 1);
    y_mantissa = zeros(numel(arguments), last + 1);
    y_exponent2 = zeros(numel(arguments), last + 1);
end

for row = 1:numel(arguments)
    x = arguments(row);
    labels = {};
    if need_j
        if x > last + 20
            scaled = upward_regular(x, last);
            labels{end + 1} = 'scaled_upward_j'; %#ok<AGROW>
        else
            adaptive_extra = max(round(extra), ...
                ceil(8 .* nthroot(max(1, x), 3)));
            scaled = miller_regular(x, last, adaptive_extra);
            labels{end + 1} = 'scaled_miller_j'; %#ok<AGROW>
        end
        [j_all(row, :), underflow, overflow] = scaled_to_double(scaled);
        if want_scaled_state
            [j_mantissa(row, :), j_exponent2(row, :)] = ...
                scaled_components(scaled);
        end
        underflow_count(row) = underflow_count(row) + underflow;
        overflow_count(row) = overflow_count(row) + overflow;
        maximum_residual(row) = max(maximum_residual(row), ...
            recurrence_residual(j_all(row, :), x));
    end
    if need_y
        scaled = upward_neumann(x, last);
        [y_all(row, :), underflow, overflow] = scaled_to_double(scaled);
        if want_scaled_state
            [y_mantissa(row, :), y_exponent2(row, :)] = ...
                scaled_components(scaled);
        end
        labels{end + 1} = 'scaled_upward_y'; %#ok<AGROW>
        underflow_count(row) = underflow_count(row) + underflow;
        overflow_count(row) = overflow_count(row) + overflow;
        maximum_residual(row) = max(maximum_residual(row), ...
            recurrence_residual(y_all(row, :), x));
    end
    method{row} = join_labels(labels);
end

if any(overflow_count > 0)
    error('high_order_spherical_radial:Range', ...
        ['The requested radial function exceeds the representable FP64 ', ...
         'range for at least one order/argument pair.']);
end
switch family
    case 'j', all_values = j_all;
    case 'y', all_values = y_all;
    case 'h1', all_values = complex(j_all, y_all);
    case 'h2', all_values = complex(j_all, -y_all);
end
columns = n_values + 1;
value = all_values(:, columns);
radial_two = NaN(size(value));
for column = 1:numel(n_values)
    n = n_values(column);
    if n >= 1
        radial_two(:, column) = ((n + 1) .* all_values(:, n) - ...
            n .* all_values(:, n + 2)) ./ (2 .* n + 1);
    end
end
diagnostics = struct('family', family, 'orders', n_values, ...
    'arguments', arguments, 'method', {method}, ...
    'maximum_recurrence_residual', maximum_residual, ...
    'underflowed_values', underflow_count, ...
    'overflowed_values', overflow_count, 'precision', 'fp64', ...
        'public_path', 'mandatory_high_order', ...
    'scaled_state_available', want_scaled_state);
scaled_state = [];
if want_scaled_state
    scaled_state = struct( ...
        'format_id', 'drd_scaled_spherical_radial_fp64', ...
        'schema_version', 1, 'basis', 'base_2_mantissa_exponent', ...
        'normalization', ...
            'spherical radial recurrence cache; not Hansen Q coefficients', ...
        'family', family, 'orders_stored', 0:last, ...
        'requested_orders', n_values, 'arguments', arguments, ...
        'j_mantissa', j_mantissa, 'j_exponent2', j_exponent2, ...
        'y_mantissa', y_mantissa, 'y_exponent2', y_exponent2, ...
        'reconstruction', ...
            'primitive = mantissa .* 2.^exponent2; h1=j+i*y; h2=j-i*y');
    if logical_option(options, 'return_scaled_state', false)
        diagnostics.scaled_state = scaled_state;
    end
end
end

function values = upward_regular(x, last)
values = repmat(scaled_zero(), 1, last + 1);
values(1) = scaled_from_double(stable_j0(x));
if last == 0, return; end
values(2) = scaled_from_double(stable_j1(x));
for n = 1:last - 1
    values(n + 2) = scaled_subtract( ...
        scaled_multiply(values(n + 1), (2 .* n + 1) ./ x), values(n));
end
end

function values = miller_regular(x, last, extra)
top = last + max(extra, 32);
values = repmat(scaled_zero(), 1, last + 1);
next = scaled_zero();
current = scaled_from_double(1);
for n = top:-1:1
    if n <= last, values(n + 1) = current; end
    previous = scaled_subtract( ...
        scaled_multiply(current, (2 .* n + 1) ./ x), next);
    next = current;
    current = previous;
end
values(1) = current;
exact = [scaled_from_double(stable_j0(x)), ...
    scaled_from_double(stable_j1(x))];
if scaled_abs_ge(exact(1), exact(2)), anchor = 1; else, anchor = 2; end
factor = scaled_divide(exact(anchor), values(anchor));
for index = 1:numel(values)
    values(index) = scaled_product(values(index), factor);
end
end

function values = upward_neumann(x, last)
values = repmat(scaled_zero(), 1, last + 1);
values(1) = scaled_from_double(-cos(x) ./ x);
if last == 0, return; end
values(2) = scaled_from_double(-cos(x) ./ x.^2 - sin(x) ./ x);
for n = 1:last - 1
    values(n + 2) = scaled_subtract( ...
        scaled_multiply(values(n + 1), (2 .* n + 1) ./ x), values(n));
end
end

function value = stable_j0(x)
if x < 1e-3
    x2 = x .* x;
    value = 1 - x2 ./ 6 + x2.^2 ./ 120 - x2.^3 ./ 5040;
else
    value = sin(x) ./ x;
end
end

function value = stable_j1(x)
if x < 1e-3
    x2 = x .* x;
    value = x .* (1 ./ 3 - x2 ./ 30 + x2.^2 ./ 840);
else
    value = sin(x) ./ x.^2 - cos(x) ./ x;
end
end

function value = scaled_zero()
value = struct('mantissa', 0, 'exponent2', 0);
end

function value = scaled_from_double(input)
if input == 0
    value = scaled_zero();
else
    [mantissa, exponent2] = log2(abs(input));
    mantissa = sign(input) .* mantissa;
    value = struct('mantissa', mantissa, 'exponent2', exponent2);
end
end

function value = scaled_normalize(mantissa, exponent2)
if mantissa == 0
    value = scaled_zero();
else
    [fraction, shift] = log2(abs(mantissa));
    fraction = sign(mantissa) .* fraction;
    value = struct('mantissa', fraction, ...
        'exponent2', exponent2 + shift);
end
end

function value = scaled_multiply(input, factor)
if input.mantissa == 0 || factor == 0
    value = scaled_zero();
    return;
end
[fraction, exponent2] = log2(abs(factor));
fraction = sign(factor) .* fraction;
value = scaled_normalize(input.mantissa .* fraction, ...
    input.exponent2 + exponent2);
end

function value = scaled_product(first, second)
if first.mantissa == 0 || second.mantissa == 0
    value = scaled_zero();
else
    value = scaled_normalize(first.mantissa .* second.mantissa, ...
        first.exponent2 + second.exponent2);
end
end

function value = scaled_divide(numerator, denominator)
if denominator.mantissa == 0
    error('high_order_spherical_radial:InternalDivision', ...
        'Scaled recurrence normalization failed.');
end
value = scaled_normalize(numerator.mantissa ./ denominator.mantissa, ...
    numerator.exponent2 - denominator.exponent2);
end

function value = scaled_subtract(first, second)
second.mantissa = -second.mantissa;
value = scaled_add(first, second);
end

function value = scaled_add(first, second)
if first.mantissa == 0, value = second; return; end
if second.mantissa == 0, value = first; return; end
exponent2 = max(first.exponent2, second.exponent2);
shift_first = first.exponent2 - exponent2;
shift_second = second.exponent2 - exponent2;
if shift_first < -1074, a = 0; else, a = pow2(first.mantissa, shift_first); end
if shift_second < -1074, b = 0; else, b = pow2(second.mantissa, shift_second); end
value = scaled_normalize(a + b, exponent2);
end

function result = scaled_abs_ge(first, second)
if first.exponent2 ~= second.exponent2
    result = first.exponent2 > second.exponent2;
else
    result = abs(first.mantissa) >= abs(second.mantissa);
end
end

function [values, underflow_count, overflow_count] = scaled_to_double(scaled)
values = zeros(size(scaled));
underflow_count = 0;
overflow_count = 0;
for index = 1:numel(scaled)
    exponent2 = scaled(index).exponent2;
    if scaled(index).mantissa == 0
        values(index) = 0;
    elseif exponent2 > 1024
        values(index) = sign(scaled(index).mantissa) .* Inf;
        overflow_count = overflow_count + 1;
    elseif exponent2 < -1073
        values(index) = 0;
        underflow_count = underflow_count + 1;
    else
        values(index) = pow2(scaled(index).mantissa, exponent2);
    end
end
end

function [mantissa, exponent2] = scaled_components(values)
mantissa = zeros(size(values));
exponent2 = zeros(size(values));
for index = 1:numel(values)
    mantissa(index) = values(index).mantissa;
    exponent2(index) = values(index).exponent2;
end
end

function residual = recurrence_residual(values, x)
residual = 0;
for n = 1:numel(values) - 2
    predicted = (2 .* n + 1) ./ x .* values(n + 1) - values(n);
    scale = max([abs(values(n + 2)), ...
        abs((2 .* n + 1) ./ x .* values(n + 1)), ...
        abs(values(n)), realmin]);
    if isfinite(predicted) && isfinite(values(n + 2))
        residual = max(residual, abs(values(n + 2) - predicted) ./ scale);
    end
end
end

function result = join_labels(labels)
if isempty(labels), result = ''; return; end
result = labels{1};
for index = 2:numel(labels), result = [result, '+', labels{index}]; end %#ok<AGROW>
end

function value = option_value(options, name, fallback)
value = fallback;
if isstruct(options) && isfield(options, name) && ~isempty(options.(name))
    value = double(options.(name));
end
end


function value = logical_option(options, name, fallback)
value = fallback;
if isstruct(options) && isfield(options, name) && ~isempty(options.(name))
    value = options.(name);
end
if ~(isscalar(value) && (islogical(value) || isnumeric(value)))
    error('high_order_spherical_radial:Options', ...
        'options.%s must be a scalar logical value.', name);
end
value = logical(value);
end
