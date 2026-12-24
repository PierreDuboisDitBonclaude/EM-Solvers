function [nodes, weights] = GaussLegendreHighOrder(count, lower_bound, upper_bound)
%GAUSSLEGENDREHIGHORDER Robust Gauss-Legendre nodes and weights.
%   Uses a symmetric Newton iteration with recurrence evaluation. This
%   compact implementation is stable for the geometry orders used here and
%   avoids any dependency outside the geometry package.

if nargin < 2 || isempty(lower_bound), lower_bound = -1; end
if nargin < 3 || isempty(upper_bound), upper_bound = 1; end
if ~isscalar(count) || ~isfinite(count) || count < 2 || count ~= round(count)
    error('GaussLegendreHighOrder:Count', ...
        'count must be an integer greater than or equal to two.');
end
if ~isscalar(lower_bound) || ~isscalar(upper_bound) || ...
        ~isfinite(lower_bound) || ~isfinite(upper_bound) || ...
        lower_bound == upper_bound
    error('GaussLegendreHighOrder:Interval', ...
        'The integration bounds must be distinct finite scalars.');
end

half_count = ceil(count / 2);
positive_index = (1:half_count).';
guess = cos(pi * (positive_index - 0.25) / (count + 0.5));

for iteration = 1:20
    [polynomial, derivative] = legendre_value_and_derivative(count, guess);
    update = polynomial ./ derivative;
    guess = guess - update;
    if max(abs(update)) <= 8 * eps(max(1, max(abs(guess))))
        break;
    end
end
if iteration == 20 && max(abs(update)) > 1e-13
    error('GaussLegendreHighOrder:Convergence', ...
        'Gauss-Legendre node iteration did not converge.');
end

[~, derivative] = legendre_value_and_derivative(count, guess);
positive_weights = 2 ./ ((1 - guess.^2) .* derivative.^2);
if mod(count, 2) == 0
    unit_nodes = [-guess; flipud(guess)];
    unit_weights = [positive_weights; flipud(positive_weights)];
else
    guess(end) = 0;
    unit_nodes = [-guess(1:end-1); 0; flipud(guess(1:end-1))];
    unit_weights = [positive_weights(1:end-1); positive_weights(end); ...
        flipud(positive_weights(1:end-1))];
end

scale = (upper_bound - lower_bound) / 2;
offset = (upper_bound + lower_bound) / 2;
nodes = offset + scale .* unit_nodes;
weights = scale .* unit_weights;
end

function [value, derivative] = legendre_value_and_derivative(order, x)
previous = ones(size(x));
value = x;
if order == 1
    derivative = ones(size(x));
    return;
end
for degree = 2:order
    next = ((2 * degree - 1) .* x .* value - ...
        (degree - 1) .* previous) / degree;
    previous = value;
    value = next;
end
derivative = order .* (previous - x .* value) ./ (1 - x.^2);
end
