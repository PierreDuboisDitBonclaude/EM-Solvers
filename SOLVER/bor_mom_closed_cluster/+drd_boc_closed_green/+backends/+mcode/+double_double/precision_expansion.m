function value = precision_expansion(operation, varargin)
%PRECISION_EXPANSION Complex floating-point expansion arithmetic in M-code.
% Components are ordered from largest to smallest magnitude.  Two
% components implement double-double; four implement quad-double.

switch lower(char(operation))
    case 'from_double'
        value = from_double(varargin{1}, varargin{2});
    case 'pi'
        value = pi_value(varargin{1});
    case 'zero'
        value = zero_value(varargin{1}, varargin{2});
    case 'add'
        value = add_values(varargin{1}, varargin{2});
    case 'scale'
        value = multiply_complex_double(varargin{1}, varargin{2});
    case 'multiply'
        value = multiply_values(varargin{1}, varargin{2});
    case 'divide'
        value = divide_values(varargin{1}, varargin{2});
    case 'sqrt'
        value = sqrt_value(varargin{1});
    case 'sum'
        value = sum_values(varargin{1}, varargin{2});
    case 'cis'
        value = complex_exponential(varargin{1}, varargin{2});
    case 'to_double'
        value = sum(varargin{1}.real_components, ndims(varargin{1}.real_components)) + ...
            1i .* sum(varargin{1}.imag_components, ndims(varargin{1}.imag_components));
    otherwise
        error('precision_expansion:Operation', 'Unknown operation %s.', operation);
end

function value = pi_value(component_count)
components = [3.141592653589793116e+00, 1.224646799147353207e-16, ...
    -2.994769809718339666e-33, 1.112454220863365282e-49];
value = zero_value([1, 1], component_count);
value.real_components(1, 1, :) = reshape(components(1:component_count), ...
    [1, 1, component_count]);
end

function value = divide_values(numerator, denominator)
check_compatible(numerator, denominator);
if any(denominator.imag_components(:) ~= 0)
    conjugate = denominator;
    conjugate.imag_components = -conjugate.imag_components;
    numerator = multiply_values(numerator, conjugate);
    denominator = multiply_values(denominator, conjugate);
end
approximation = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('to_double', denominator);
if any(approximation(:) == 0)
    error('precision_expansion:DivideByZero', 'Expansion denominator is zero.');
end
inverse = from_double(1 ./ approximation, denominator.component_count);
two = from_double(2 .* ones(denominator.value_size), denominator.component_count);
for iteration = 1:(denominator.component_count + 2)
    inverse = multiply_values(inverse, add_values(two, ...
        multiply_complex_double(multiply_values(denominator, inverse), -1)));
end
value = multiply_values(numerator, inverse);
end

function value = sqrt_value(input)
if any(input.imag_components(:) ~= 0)
    error('precision_expansion:Sqrt', 'Only real square roots are supported.');
end
approximation = real(drd_boc_closed_green.backends.mcode.double_double.precision_expansion('to_double', input));
if any(approximation(:) < 0)
    error('precision_expansion:Sqrt', 'Square-root input must be nonnegative.');
end
value = from_double(sqrt(approximation), input.component_count);
active = approximation > 0;
for iteration = 1:(input.component_count + 2)
    candidate = multiply_complex_double(add_values(value, ...
        divide_values(input, value)), 0.5);
    value.real_components = select_components(value.real_components, ...
        candidate.real_components, active);
end
end

function output = select_components(original, replacement, mask)
output = original;
for limb = 1:size(original, ndims(original))
    index = repmat({':'}, 1, ndims(original)); index{end} = limb;
    old = original(index{:}); new = replacement(index{:});
    old(mask) = new(mask); output(index{:}) = old;
end
end

function value = multiply_values(first, second)
check_compatible(first, second);
rr = expansion_multiply_real(first.real_components, second.real_components, ...
    first.component_count);
ii = expansion_multiply_real(first.imag_components, second.imag_components, ...
    first.component_count);
ri = expansion_multiply_real(first.real_components, second.imag_components, ...
    first.component_count);
ir = expansion_multiply_real(first.imag_components, second.real_components, ...
    first.component_count);
real_components = expansion_accumulate(cat(ndims(rr), rr, -ii), ...
    first.component_count);
imag_components = expansion_accumulate(cat(ndims(ri), ri, ir), ...
    first.component_count);
value = make_value(real_components, imag_components, ...
    first.value_size, first.component_count);
end

function value = sum_values(input, dimension)
if dimension < 1 || dimension > numel(input.value_size)
    error('precision_expansion:Dimension', 'Invalid sum dimension.');
end
output_size = input.value_size;
count = output_size(dimension);
output_size(dimension) = 1;
value = zero_value(output_size, input.component_count);
index = repmat({':'}, 1, numel(input.value_size) + 1);
for item = 1:count
    index{dimension} = item;
    index{end} = ':';
    real_components = input.real_components(index{:});
    imag_components = input.imag_components(index{:});
    real_components = reshape(real_components, [output_size, input.component_count]);
    imag_components = reshape(imag_components, [output_size, input.component_count]);
    term = make_value(real_components, imag_components, output_size, ...
        input.component_count);
    value = add_values(value, term);
end
end

function value = complex_exponential(angle, component_count)
if isstruct(angle)
    if angle.component_count ~= component_count
        error('precision_expansion:Precision', 'Expansion precision differs.');
    end
    angle_value = angle;
    shape = angle.value_size;
    angle_approximation = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('to_double', angle);
else
    angle = double(angle);
    shape = size(angle);
    angle_value = from_double(angle, component_count);
    angle_approximation = angle;
end
pi_half = [1.570796326794896558e+00, 6.123233995736766036e-17, ...
    -1.497384904859169833e-33, 5.562271104316826408e-50];
pi_half = pi_half(1:component_count);
constant = zero_value(shape, component_count);
constant.real_components = repmat(reshape(pi_half, ...
    [ones(1, numel(shape)), component_count]), [shape, 1]);
quadrant = round(angle_approximation ./ pi_half(1));
remainder = add_values(angle_value, ...
    multiply_complex_double(constant, -quadrant));
r2 = multiply_values(remainder, remainder);
sin_value = remainder;
cos_value = from_double(ones(shape), component_count);
sin_term = remainder;
cos_term = cos_value;
iteration_count = 18 + 12 * component_count;
for order = 1:iteration_count
    sin_term = divide_real_by_double(multiply_values(sin_term, ...
        multiply_complex_double(r2, -1)), (2 * order) * (2 * order + 1));
    cos_term = divide_real_by_double(multiply_values(cos_term, ...
        multiply_complex_double(r2, -1)), (2 * order - 1) * (2 * order));
    sin_value = add_values(sin_value, sin_term);
    cos_value = add_values(cos_value, cos_term);
end
zero = zero_value(shape, component_count);
sin_components = sin_value.real_components;
cos_components = cos_value.real_components;
result_sin = zero.real_components;
result_cos = zero.real_components;
component_index = repmat({':'}, 1, numel(shape) + 1);
for limb = 1:component_count
    component_index{end} = limb;
    s = sin_components(component_index{:});
    c = cos_components(component_index{:});
    output_s = zeros(shape);
    output_c = zeros(shape);
    q = mod(quadrant, 4);
    output_s(q == 0) = s(q == 0); output_c(q == 0) = c(q == 0);
    output_s(q == 1) = c(q == 1); output_c(q == 1) = -s(q == 1);
    output_s(q == 2) = -s(q == 2); output_c(q == 2) = -c(q == 2);
    output_s(q == 3) = -c(q == 3); output_c(q == 3) = s(q == 3);
    result_sin(component_index{:}) = output_s;
    result_cos(component_index{:}) = output_c;
end
value = make_value(result_cos, result_sin, shape, component_count);
end

function value = divide_real_by_double(input, denominator)
if ~isscalar(denominator) || denominator == 0
    error('precision_expansion:Divide', 'Denominator must be a nonzero scalar.');
end
value = zero_value(input.value_size, input.component_count);
residual = input;
component_index = repmat({':'}, 1, numel(input.value_size) + 1);
for limb = 1:input.component_count
    component_index{end} = 1;
    quotient = residual.real_components(component_index{:}) ./ denominator;
    term = from_double(quotient, input.component_count);
    value = add_values(value, term);
    residual = add_values(residual, ...
        multiply_complex_double(term, -denominator));
end
end

function output = expansion_multiply_real(first, second, component_count)
value_size = size(first); value_size(end) = [];
terms = zeros([value_size, 2 * component_count * component_count]);
first_index = repmat({':'}, 1, numel(value_size) + 1);
second_index = first_index;
term_index = first_index;
term = 0;
for first_limb = 1:component_count
    first_index{end} = first_limb;
    for second_limb = 1:component_count
        second_index{end} = second_limb;
        [high, low] = two_product(first(first_index{:}), second(second_index{:}));
        term = term + 1; term_index{end} = term; terms(term_index{:}) = high;
        term = term + 1; term_index{end} = term; terms(term_index{:}) = low;
    end
end
output = expansion_accumulate(terms, component_count);
end
end

function value = from_double(input, component_count)
shape = size(input);
real_components = zeros([shape, component_count]);
imag_components = zeros([shape, component_count]);
index = repmat({':'}, 1, numel(shape) + 1);
index{end} = 1;
real_components(index{:}) = real(input);
imag_components(index{:}) = imag(input);
value = make_value(real_components, imag_components, shape, component_count);
end

function value = zero_value(shape, component_count)
value = make_value(zeros([shape, component_count]), ...
    zeros([shape, component_count]), shape, component_count);
end

function value = add_values(first, second)
check_compatible(first, second);
real_components = expansion_accumulate(cat(ndims(first.real_components), ...
    first.real_components, second.real_components), first.component_count);
imag_components = expansion_accumulate(cat(ndims(first.imag_components), ...
    first.imag_components, second.imag_components), first.component_count);
value = make_value(real_components, imag_components, ...
    first.value_size, first.component_count);
end

function value = multiply_complex_double(input, factor)
factor = complex(double(factor));
if ~(isscalar(factor) || isequal(size(factor), input.value_size))
    error('precision_expansion:Shape', 'Scale factor has incompatible shape.');
end
real_factor = real(factor);
imag_factor = imag(factor);
real_terms = cat(ndims(input.real_components), ...
    expansion_product_double(input.real_components, real_factor), ...
    -expansion_product_double(input.imag_components, imag_factor));
imag_terms = cat(ndims(input.imag_components), ...
    expansion_product_double(input.real_components, imag_factor), ...
    expansion_product_double(input.imag_components, real_factor));
value = make_value(expansion_accumulate(real_terms, input.component_count), ...
    expansion_accumulate(imag_terms, input.component_count), ...
    input.value_size, input.component_count);
end

function output = expansion_product_double(components, factor)
component_count = size(components, ndims(components));
value_size = size(components);
value_size(end) = [];
if isscalar(factor), factor = repmat(factor, value_size); end
output = zeros([value_size, 2 * component_count]);
source_index = repmat({':'}, 1, numel(value_size) + 1);
high_index = source_index;
low_index = source_index;
for component = 1:component_count
    source_index{end} = component;
    high_index{end} = 2 * component - 1;
    low_index{end} = 2 * component;
    [high, low] = two_product(components(source_index{:}), factor);
    output(high_index{:}) = high;
    output(low_index{:}) = low;
end
end

function output = expansion_accumulate(terms, component_count)
term_count = size(terms, ndims(terms));
value_size = size(terms);
value_size(end) = [];
output = zeros([value_size, component_count]);
term_index = repmat({':'}, 1, numel(value_size) + 1);
component_index = term_index;
for term = 1:term_count
    term_index{end} = term;
    residual = terms(term_index{:});
    for component = 1:component_count
        component_index{end} = component;
        [leading, residual] = two_sum(output(component_index{:}), residual);
        output(component_index{:}) = leading;
    end
end
% A second distillation pass restores the nonoverlap lost when terms had
% very different magnitudes.  Every discarded bit is fed to a lower limb.
for pass = 1:2
    for component = 1:(component_count - 1)
        component_index{end} = component;
        leading = output(component_index{:});
        component_index{end} = component + 1;
        trailing = output(component_index{:});
        [leading, trailing] = two_sum(leading, trailing);
        component_index{end} = component;
        output(component_index{:}) = leading;
        component_index{end} = component + 1;
        output(component_index{:}) = trailing;
    end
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
second_error = second - second_virtual;
first_error = first - first_virtual;
error_value = first_error + second_error;
end

function value = make_value(real_components, imag_components, value_size, component_count)
value = struct('real_components', real_components, ...
    'imag_components', imag_components, 'value_size', value_size, ...
    'component_count', component_count);
end

function check_compatible(first, second)
if first.component_count ~= second.component_count || ...
        ~isequal(first.value_size, second.value_size)
    error('precision_expansion:Shape', 'Expansion operands are incompatible.');
end
end
