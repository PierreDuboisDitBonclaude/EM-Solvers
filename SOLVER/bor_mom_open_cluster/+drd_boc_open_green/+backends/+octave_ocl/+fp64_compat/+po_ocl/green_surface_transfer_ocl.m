function [E, H, detail] = green_surface_transfer_ocl( ...
        source, target, phys, options)
%GREEN_SURFACE_TRANSFER_OCL Octave OCL direct pairwise Green backend.

if exist('OCTAVE_VERSION', 'builtin') == 0
    error('green_surface_transfer_ocl:Runtime', ...
        'This backend requires GNU Octave and its ocl package.');
end
algorithm = strtrim(char(value(options, 'algorithm', 'direct')));
if ~strcmpi(algorithm, 'direct')
    error('green_surface_transfer_ocl:Algorithm', ...
        'The backend evaluates the direct pairwise Green kernel only.');
end
[E, H, detail] = ocl_pairwise(double(target.xyz_m), ...
    double(source.xyz_m), complex(double(source.J_Apm)), ...
    double(source.dS_m2(:)), phys, options);
end

function [E_total, H_total, detail] = ocl_pairwise( ...
        observation, source, current, weight, phys, options)
calculate_E = logical(value(options, 'calculate_electric', false));
calculate_H = logical(value(options, 'calculate_magnetic', true));
if ~calculate_E && ~calculate_H
    error('At least one of E or H must be requested.');
end
pkg load ocl;
source_count = size(source, 1);
observation_count = size(observation, 1);
memory_mb = double(value(options, 'ocl_pair_memory_mb', 512));
bytes_per_pair = 176;
block_size = max(1, floor(memory_mb*1024^2 / ...
    max(source_count*bytes_per_pair, 1)));
block_size = min(block_size, observation_count);
block_count = ceil(observation_count/block_size);
if calculate_E, E_total = complex(zeros(observation_count, 3)); else, E_total = []; end
if calculate_H, H_total = complex(zeros(observation_count, 3)); else, H_total = []; end

source_x = gpuArray(source(:, 1));
source_y = gpuArray(source(:, 2));
source_z = gpuArray(source(:, 3));
current_x = gpuArray(current(:, 1));
current_y = gpuArray(current(:, 2));
current_z = gpuArray(current(:, 3));
weight_gpu = gpuArray(weight(:));
weighted_x = current_x .* weight_gpu;
weighted_y = current_y .* weight_gpu;
weighted_z = current_z .* weight_gpu;
started = tic;
for block_index = 1:block_count
    first_row = (block_index - 1)*block_size + 1;
    rows = first_row:min(observation_count, block_index*block_size);
    count = numel(rows);
    ox = gpuArray(observation(rows, 1));
    oy = gpuArray(observation(rows, 2));
    oz = gpuArray(observation(rows, 3));
    dx = repmat(ox, 1, source_count) - repmat(source_x.', count, 1);
    dy = repmat(oy, 1, source_count) - repmat(source_y.', count, 1);
    dz = repmat(oz, 1, source_count) - repmat(source_z.', count, 1);
    distance = sqrt(dx.^2 + dy.^2 + dz.^2);
    ux = dx ./ distance;
    uy = dy ./ distance;
    uz = dz ./ distance;
    clear dx dy dz
    phase_kernel = exp(complex(0, -phys.k).*distance) ./ (4*pi);
    G1 = -phase_kernel .* (1 + complex(0, phys.k).*distance) ./ ...
        distance.^2;
    if calculate_H
        gx = G1.*ux; gy = G1.*uy; gz = G1.*uz;
        H_total(rows, :) = [gather(gy*weighted_z - gz*weighted_y), ...
            gather(gz*weighted_x - gx*weighted_z), ...
            gather(gx*weighted_y - gy*weighted_x)];
    end
    if calculate_E
        G = phase_kernel ./ distance;
        G2 = phase_kernel .* (2 + complex(0, 2*phys.k).*distance - ...
            phys.k^2.*distance.^2) ./ distance.^3;
        radial_derivative = G1 ./ distance;
        radial_current = ...
            ux.*repmat(current_x.', count, 1) + ...
            uy.*repmat(current_y.', count, 1) + ...
            uz.*repmat(current_z.', count, 1);
        factor = complex(0, -2*pi*phys.f*phys.mu_0);
        E_total(rows, :) = [ ...
            electric_component(ux, current_x, radial_current, G, G2, ...
                radial_derivative, phys.k, weight_gpu, factor), ...
            electric_component(uy, current_y, radial_current, G, G2, ...
                radial_derivative, phys.k, weight_gpu, factor), ...
            electric_component(uz, current_z, radial_current, G, G2, ...
                radial_derivative, phys.k, weight_gpu, factor)];
    end
end
detail = struct('implementation', 'octave_ocl_pairwise', ...
    'precision', 'fp64', 'source_count', source_count, ...
    'observation_count', observation_count, 'block_count', block_count, ...
    'block_size', block_size, 'calculate_electric', calculate_E, ...
    'calculate_magnetic', calculate_H, 'elapsed_seconds', toc(started));
end

function component = electric_component(direction, current, radial_current, ...
        G, G2, radial_derivative, k, weight, factor)
radial = direction .* radial_current;
transverse = repmat(current.', size(direction, 1), 1) - radial;
hessian = G2.*radial + radial_derivative.*transverse;
dyadic = G.*repmat(current.', size(direction, 1), 1) + hessian./k^2;
component = gather(factor.*(dyadic*weight));
end

function result = value(options, name, fallback)
result = fallback;
if isstruct(options) && isfield(options, name) && ~isempty(options.(name))
    result = options.(name);
end
end
