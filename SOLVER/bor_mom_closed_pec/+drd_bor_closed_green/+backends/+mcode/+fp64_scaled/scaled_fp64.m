function value = scaled_fp64(operation, varargin)
%SCALED_FP64 Base-2 scaled complex FP64 arithmetic.
% A value is stored as VALUE.mantissa .* 2.^VALUE.exponent2. The complex
% mantissa is normalized while the exponent remains an ordinary integer.

switch lower(char(operation))
    case 'zero'
        value = make_value(complex(zeros(varargin{1})), zeros(varargin{1}));
    case 'from_double'
        input = varargin{1};
        value = normalize_value(input, zeros(size(input)));
    case 'from_parts'
        value = normalize_value(varargin{1}, varargin{2});
    case 'add'
        value = add_values(varargin{1}, varargin{2});
    case 'multiply'
        first = varargin{1};
        second = varargin{2};
        value = normalize_value(first.mantissa .* second.mantissa, ...
            first.exponent2 + second.exponent2);
    case 'divide'
        first = varargin{1};
        second = varargin{2};
        shape = compatible_shape(first.mantissa, second.mantissa);
        first = expand_value(first, shape);
        second = expand_value(second, shape);
        if any(second.mantissa(:) == 0)
            error('scaled_fp64:DivideByZero', ...
                'A scaled denominator is zero.');
        end
        value = normalize_value(first.mantissa ./ second.mantissa, ...
            first.exponent2 - second.exponent2);
    case 'scale'
        value = add_scale(varargin{1}, varargin{2});
    case 'sum'
        value = sum_values(varargin{1}, varargin{2});
    case 'to_double'
        value = to_double(varargin{1});
    otherwise
        error('scaled_fp64:Operation', 'Unknown operation: %s.', operation);
end
end

function value = make_value(mantissa, exponent2)
value = struct('mantissa', mantissa, 'exponent2', exponent2);
end

function value = normalize_value(mantissa, exponent2)
if ~isequal(size(mantissa), size(exponent2))
    if isscalar(exponent2)
        exponent2 = repmat(exponent2, size(mantissa));
    else
        error('scaled_fp64:Shape', 'Mantissa and exponent shapes differ.');
    end
end
active = mantissa ~= 0;
shift = zeros(size(exponent2));
if any(active(:))
    [~, shift(active)] = log2(abs(mantissa(active)));
    mantissa(active) = mantissa(active) .* pow2(1, -shift(active));
    exponent2(active) = exponent2(active) + shift(active);
end
exponent2(~active) = 0;
value = make_value(mantissa, exponent2);
end

function value = add_values(first, second)
shape = compatible_shape(first.mantissa, second.mantissa);
first = expand_value(first, shape);
second = expand_value(second, shape);
exponent2 = max(first.exponent2, second.exponent2);
first_shift = first.exponent2 - exponent2;
second_shift = second.exponent2 - exponent2;
first_term = first.mantissa .* pow2(1, max(first_shift, -1075));
second_term = second.mantissa .* pow2(1, max(second_shift, -1075));
first_term(first_shift < -1074) = 0;
second_term(second_shift < -1074) = 0;
value = normalize_value(first_term + second_term, exponent2);
end

function value = add_scale(input, factor)
factor_value = drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('from_double', factor);
shape = compatible_shape(input.mantissa, factor_value.mantissa);
input = expand_value(input, shape);
factor_value = expand_value(factor_value, shape);
value = normalize_value(input.mantissa .* factor_value.mantissa, ...
    input.exponent2 + factor_value.exponent2);
end

function value = sum_values(input, dimension)
if nargin < 2 || isempty(dimension)
    dimension = find(size(input.mantissa) ~= 1, 1);
    if isempty(dimension), dimension = 1; end
end
active_exponent = input.exponent2;
active_exponent(input.mantissa == 0) = -Inf;
maximum = max(active_exponent, [], dimension);
empty = ~isfinite(maximum);
maximum(empty) = 0;
shift = bsxfun(@minus, input.exponent2, maximum);
terms = input.mantissa .* pow2(1, max(shift, -1075));
terms(shift < -1074) = 0;
mantissa = sum(terms, dimension);
value = normalize_value(mantissa, maximum);
end

function output = to_double(input)
output = input.mantissa .* pow2(1, input.exponent2);
end

function shape = compatible_shape(first, second)
if isequal(size(first), size(second))
    shape = size(first);
elseif isscalar(first)
    shape = size(second);
elseif isscalar(second)
    shape = size(first);
else
    error('scaled_fp64:Shape', 'Scaled operands have incompatible shapes.');
end
end

function value = expand_value(value, shape)
if isscalar(value.mantissa) && ~isequal(size(value.mantissa), shape)
    value.mantissa = repmat(value.mantissa, shape);
    value.exponent2 = repmat(value.exponent2, shape);
end
end
