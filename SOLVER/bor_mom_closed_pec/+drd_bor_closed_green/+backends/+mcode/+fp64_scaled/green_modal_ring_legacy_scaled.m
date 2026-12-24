function [E, H, detail] = green_modal_ring_legacy_scaled( ...
        source_xyz, source_J, weight, target_xyz, phys, calculate_E, options)
%GREEN_MODAL_RING_LEGACY_SCALED Independent scaled legacy Green kernel.

block_size = max(1, round(double(option(options, 'target_block_size', 64))));
E_scaled = drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('zero', size(target_xyz));
H_scaled = drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('zero', size(target_xyz));
started = tic;
for first = 1:block_size:size(target_xyz, 1)
    rows = first:min(first + block_size - 1, size(target_xyz, 1));
    [Eb, Hb] = green_block_scaled(target_xyz(rows, :), source_xyz, ...
        source_J, weight, phys, calculate_E);
    H_scaled.mantissa(rows, :) = Hb.mantissa;
    H_scaled.exponent2(rows, :) = Hb.exponent2;
    if calculate_E
        E_scaled.mantissa(rows, :) = Eb.mantissa;
        E_scaled.exponent2(rows, :) = Eb.exponent2;
    end
end
H = drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('to_double', H_scaled);
if calculate_E, E = drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('to_double', E_scaled); else, E = []; end
detail = struct('method', 'independent_modal_ring_green_fp64_scaled', ...
    'block_size', block_size, ...
    'interaction_count', double(size(source_xyz, 1))* ...
        double(size(target_xyz, 1)), ...
    'elapsed_seconds', toc(started), 'precision', 'fp64_scaled', ...
    'mantissa_exponent_propagated', true, ...
    'scaled_output', struct('E', E_scaled, 'H', H_scaled));
end

function [E, H] = green_block_scaled(observation, source, current, ...
        weight, phys, calculate_E)
current = scaled_current(current);
dx = bsxfun(@minus, observation(:, 1), source(:, 1).');
dy = bsxfun(@minus, observation(:, 2), source(:, 2).');
dz = bsxfun(@minus, observation(:, 3), source(:, 3).');
distance = sqrt(dx.^2 + dy.^2 + dz.^2);
if any(distance(:) <= 0)
    error('green_surface_transfer:CoincidentPoints', ...
        'Source and target points must not coincide.');
end
ux = dx ./ distance; uy = dy ./ distance; uz = dz ./ distance;
phase = exp(-1i .* phys.k .* distance) ./ (4 .* pi);
G1 = drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('from_double', phase), ...
    -(1 + 1i .* phys.k .* distance) ./ distance.^2);
gx = drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', G1, ux);
gy = drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', G1, uy);
gz = drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', G1, uz);
weighted_J = drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', current, repmat(weight, 1, 3));
H = drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('zero', [size(observation, 1), 3]);
H = set_component(H, 1, difference_sum(gy, component(weighted_J, 3), ...
    gz, component(weighted_J, 2)));
H = set_component(H, 2, difference_sum(gz, component(weighted_J, 1), ...
    gx, component(weighted_J, 3)));
H = set_component(H, 3, difference_sum(gx, component(weighted_J, 2), ...
    gy, component(weighted_J, 1)));
if ~calculate_E
    E = drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('zero', [size(observation, 1), 3]);
    return;
end

G = drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('from_double', phase), 1 ./ distance);
G2 = drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('from_double', phase), ...
    (2 + 2i .* phys.k .* distance - phys.k.^2 .* distance.^2) ./ ...
    distance.^3);
radial_derivative = drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', G1, 1 ./ distance);
radial_current = drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('add', ...
    drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', source_rows(component(current, 1), ...
        size(observation, 1)), ux), ...
    drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('add', ...
        drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', source_rows(component(current, 2), ...
            size(observation, 1)), uy), ...
        drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', source_rows(component(current, 3), ...
            size(observation, 1)), uz)));
factor = -1i .* (2 .* pi .* phys.f) .* phys.mu_0;
E = drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('zero', [size(observation, 1), 3]);
E = set_component(E, 1, electric_component_scaled(ux, component(current, 1), ...
    radial_current, G, G2, radial_derivative, phys.k, weight, factor));
E = set_component(E, 2, electric_component_scaled(uy, component(current, 2), ...
    radial_current, G, G2, radial_derivative, phys.k, weight, factor));
E = set_component(E, 3, electric_component_scaled(uz, component(current, 3), ...
    radial_current, G, G2, radial_derivative, phys.k, weight, factor));
end

function value = difference_sum(first_kernel, first_current, ...
        second_kernel, second_current)
first_current = source_rows(first_current, size(first_kernel.mantissa, 1));
second_current = source_rows(second_current, size(second_kernel.mantissa, 1));
first = drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('multiply', first_kernel, first_current);
second = drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('multiply', second_kernel, ...
    drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', second_current, -1));
value = drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('sum', drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('add', first, second), 2);
end

function value = electric_component_scaled(direction, current, ...
        radial_current, G, G2, derivative, k, weight, factor)
current = source_rows(current, size(G.mantissa, 1));
radial = drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', radial_current, direction);
transverse = drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('add', current, ...
    drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', radial, -1));
hessian = drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('add', drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('multiply', G2, radial), ...
    drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('multiply', derivative, transverse));
dyadic = drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('add', ...
    drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('multiply', G, current), ...
    drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', hessian, 1 ./ k.^2));
weighted = drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', dyadic, ...
    repmat(weight.', size(dyadic.mantissa, 1), 1));
value = drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('sum', weighted, 2), factor);
end

function current = scaled_current(current)
if ~(isstruct(current) && isfield(current, 'mantissa') && ...
        isfield(current, 'exponent2'))
    current = drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('from_double', current);
end
end

function value = component(array, column)
value = drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('from_parts', ...
    array.mantissa(:, column), array.exponent2(:, column));
end

function rows = source_rows(column, count)
rows = drd_bor_closed_green.backends.mcode.fp64_scaled.scaled_fp64('from_parts', ...
    repmat(column.mantissa.', count, 1), ...
    repmat(column.exponent2.', count, 1));
end

function array = set_component(array, column, value)
array.mantissa(:, column) = value.mantissa;
array.exponent2(:, column) = value.exponent2;
end

function value = option(options, name, fallback)
value = fallback;
if isstruct(options) && isfield(options, name) && ~isempty(options.(name))
    value = options.(name);
end
end
