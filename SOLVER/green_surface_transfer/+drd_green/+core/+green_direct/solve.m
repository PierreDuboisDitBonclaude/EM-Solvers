function [E, H, detail] = solve(source_xyz, source_J, weight, ...
        target_xyz, phys, calculate_E, options)
%SOLVE Direct finite-distance dyadic Green surface transfer.

block_size = round(double(option(options, 'target_block_size', 64)));
block_size = max(1, block_size);
H = complex(zeros(size(target_xyz)));
if calculate_E, E = complex(zeros(size(target_xyz))); else, E = []; end
started = tic;
for first = 1:block_size:size(target_xyz, 1)
    rows = first:min(first + block_size - 1, size(target_xyz, 1));
    [Eb, Hb] = green_block(target_xyz(rows, :), source_xyz, source_J, ...
        weight, phys, calculate_E);
    H(rows, :) = Hb;
    if calculate_E, E(rows, :) = Eb; end
end
detail = struct('method', 'direct_dyadic_green', ...
    'block_size', block_size, ...
    'interaction_count', double(size(source_xyz, 1)) .* ...
        double(size(target_xyz, 1)), ...
    'elapsed_seconds', toc(started));
end

function [E, H] = green_block(observation, source, current, weight, ...
        phys, calculate_E)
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
G1 = -phase .* (1 + 1i .* phys.k .* distance) ./ distance.^2;
gx = G1 .* ux; gy = G1 .* uy; gz = G1 .* uz;
weighted_J = bsxfun(@times, current, weight);
H = [gy * weighted_J(:, 3) - gz * weighted_J(:, 2), ...
     gz * weighted_J(:, 1) - gx * weighted_J(:, 3), ...
     gx * weighted_J(:, 2) - gy * weighted_J(:, 1)];
if ~calculate_E, E = []; return; end
G = phase ./ distance;
G2 = phase .* (2 + 2i .* phys.k .* distance - ...
    phys.k.^2 .* distance.^2) ./ distance.^3;
radial_derivative = G1 ./ distance;
radial_current = bsxfun(@times, ux, current(:, 1).') + ...
    bsxfun(@times, uy, current(:, 2).') + ...
    bsxfun(@times, uz, current(:, 3).');
factor = -1i .* (2 .* pi .* phys.f) .* phys.mu_0;
E = [electric_component(ux, current(:, 1), radial_current, G, G2, ...
        radial_derivative, phys.k, weight, factor), ...
     electric_component(uy, current(:, 2), radial_current, G, G2, ...
        radial_derivative, phys.k, weight, factor), ...
     electric_component(uz, current(:, 3), radial_current, G, G2, ...
        radial_derivative, phys.k, weight, factor)];
end

function value = electric_component(direction, current, radial_current, ...
        G, G2, derivative, k, weight, factor)
radial = direction .* radial_current;
transverse = bsxfun(@minus, current.', radial);
hessian = G2 .* radial + derivative .* transverse;
dyadic = bsxfun(@times, G, current.') + hessian ./ k.^2;
value = factor .* (dyadic * weight);
end

function value = option(options, name, fallback)
value = fallback;
if isstruct(options) && isfield(options, name) && ~isempty(options.(name))
    value = options.(name);
end
end
