function [E_total, H_total, timing, plan] = POGreenCUDABlockedOctave( ...
        observation_points, source_points, source_current, source_weight, ...
        phys, maximum_observations_per_launch, kernel_variant, ...
        calculate_electric, calculate_magnetic)
%POGREENCUDABLOCKEDOCTAVE Run native blocked CUDA Green E/H kernels.

if nargin < 6 || isempty(maximum_observations_per_launch)
    maximum_observations_per_launch = 160000;
end
if nargin < 7 || isempty(kernel_variant), kernel_variant = 'direct'; end
if nargin < 8 || isempty(calculate_electric), calculate_electric = false; end
if nargin < 9 || isempty(calculate_magnetic), calculate_magnetic = true; end
if strcmpi(kernel_variant, 'mixed')
    magnetic_operation = 'green_mixed';
    electric_operation = 'green_electric_mixed';
    precision = 'mixed';
elseif strcmpi(kernel_variant, 'direct') || strcmpi(kernel_variant, 'tiled')
    magnetic_operation = 'green';
    electric_operation = 'green_electric';
    precision = 'double';
else
    error('kernel_variant must be direct, tiled, or mixed.');
end
cuda_dir = fileparts(mfilename('fullpath'));
module_dir = drd_bor_closed_green.resource_path(cuda_dir, 'octave');
bridge_dll = drd_bor_closed_green.resource_path(cuda_dir, 'runtime', 'windows-x64', ...
    'po_octave_cuda_bridge.dll');
if ~drd_bor_closed_green.native('exists', 'backends/cuda/fp64_compat/po_cuda/POGreenCUDABlockedOctave.m', drd_bor_closed_green.resource_path(module_dir, 'po_cuda_bridge_oct.oct'), 'file') || ...
        ~drd_bor_closed_green.native('exists', 'backends/cuda/fp64_compat/po_cuda/POGreenCUDABlockedOctave.m', bridge_dll, 'file')
    error(['The native Octave CUDA bridge is missing. Run ', ...
        'octave/build_octave_cuda_bridge.m with Octave.']);
end

weighted_current = bsxfun(@times, source_current, source_weight(:));
observation_count = size(observation_points, 1);
block_count = ceil(observation_count/maximum_observations_per_launch);
ranges = zeros(block_count, 2);
if calculate_electric
    E_total = complex(zeros(observation_count, 3));
else
    E_total = [];
end
if calculate_magnetic
    H_total = complex(zeros(observation_count, 3));
else
    H_total = [];
end
electric_seconds = zeros(block_count, 1);
magnetic_seconds = zeros(block_count, 1);
total_timer = tic;
for block_index = 1:block_count
    first_row = (block_index - 1)*maximum_observations_per_launch + 1;
    last_row = min(observation_count, ...
        block_index*maximum_observations_per_launch);
    rows = first_row:last_row;
    ranges(block_index, :) = [first_row, last_row];
    if calculate_magnetic
        started = tic;
        H_total(rows, :) = drd_bor_closed_green.native('call', 'backends/cuda/fp64_compat/po_cuda/POGreenCUDABlockedOctave.m', 'po_cuda_bridge_oct', magnetic_operation, ...
            bridge_dll, double(observation_points(rows, :)), ...
            double(source_points), double(weighted_current), double(phys.k));
        magnetic_seconds(block_index) = toc(started);
    end
    if calculate_electric
        started = tic;
        E_total(rows, :) = drd_bor_closed_green.native('call', 'backends/cuda/fp64_compat/po_cuda/POGreenCUDABlockedOctave.m', 'po_cuda_bridge_oct', electric_operation, ...
            bridge_dll, double(observation_points(rows, :)), ...
            double(source_points), double(weighted_current), double(phys.k), ...
            double(2*pi*phys.f*phys.mu_0));
        electric_seconds(block_index) = toc(started);
    end
end
wall_seconds = toc(total_timer);
timing = struct('backend', 'gpu', 'runtime', 'octave_native', ...
    'precision', precision, 'kernel_variant', lower(kernel_variant), ...
    'thread_count', 64, 'source_count', size(source_points, 1), ...
    'observation_count', observation_count, 'block_count', block_count, ...
    'calculate_electric', logical(calculate_electric), ...
    'calculate_magnetic', logical(calculate_magnetic), ...
    'electric_kernel_seconds', sum(electric_seconds), ...
    'magnetic_kernel_seconds', sum(magnetic_seconds), ...
    'kernel_seconds', sum(electric_seconds) + sum(magnetic_seconds), ...
    'block_electric_seconds', electric_seconds, ...
    'block_magnetic_seconds', magnetic_seconds, ...
    'total_seconds', wall_seconds, 'wall_seconds', wall_seconds);
plan = struct('method', ['cuda_green_', lower(kernel_variant)], ...
    'backend', 'gpu', 'runtime', 'octave_native', ...
    'block_count', block_count, ...
    'block_size', maximum_observations_per_launch, 'ranges', ranges, ...
    'thread_count', 64, 'precision', precision);
end
