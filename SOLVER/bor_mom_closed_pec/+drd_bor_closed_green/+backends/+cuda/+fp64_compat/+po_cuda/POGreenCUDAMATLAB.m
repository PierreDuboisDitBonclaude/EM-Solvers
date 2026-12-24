function [E, H, timing] = POGreenCUDAMATLAB( ...
        observation_points, source_points, source_current, source_weight, ...
        phys, kernel_variant, thread_count, calculate_electric, ...
        calculate_magnetic)
%POGREENCUDAMATLAB Native CUDA finite-distance Green E/H kernel.

    if nargin < 6 || isempty(kernel_variant), kernel_variant = 'direct'; end
    if nargin < 7 || isempty(thread_count), thread_count = 64; end
    if nargin < 8 || isempty(calculate_electric), calculate_electric = false; end
    if nargin < 9 || isempty(calculate_magnetic), calculate_magnetic = true; end
    calculate_electric = logical(calculate_electric);
    calculate_magnetic = logical(calculate_magnetic);
    validate_inputs(observation_points, source_points, source_current, ...
        source_weight, phys, kernel_variant, thread_count);
    if ~calculate_electric && ~calculate_magnetic
        error('At least one of E or H must be requested.');
    end

    cuda_dir = fileparts(mfilename('fullpath'));
    ptx_file = drd_bor_closed_green.resource_path(cuda_dir, 'build', 'po_green_kernels.ptx');
    if ~drd_bor_closed_green.native('exists', 'backends/cuda/fp64_compat/po_cuda/POGreenCUDAMATLAB.m', ptx_file, 'file')
        error(['CUDA PTX is missing. Run build_po_cuda_kernels ', ...
            'before this function.']);
    end
    if strcmpi(kernel_variant, 'direct')
        magnetic_entry = 'po_green_direct_f64';
        electric_entry = 'po_green_electric_f64';
    elseif strcmpi(kernel_variant, 'tiled')
        magnetic_entry = 'po_green_tiled_f64';
        electric_entry = 'po_green_electric_f64';
    elseif strcmpi(kernel_variant, 'mixed')
        magnetic_entry = 'po_green_mixed_tiles_f64';
        electric_entry = 'po_green_electric_mixed_tiles_f64';
    else
        error('kernel_variant must be direct, tiled, or mixed.');
    end

    weighted_current = bsxfun(@times, source_current, source_weight(:));
    observation_count = size(observation_points, 1);
    source_count = size(source_points, 1);
    device = gpuDevice;
    wait(device);
    transfer_timer = tic;
    input = transfer_inputs(observation_points, source_points, ...
        weighted_current, observation_count);
    wait(device);
    transfer_to_gpu_seconds = toc(transfer_timer);

    magnetic_seconds = 0;
    electric_seconds = 0;
    if calculate_magnetic
        kernel = make_kernel(ptx_file, magnetic_entry, false, ...
            thread_count, observation_count, kernel_variant);
        wait(device);
        started = tic;
        magnetic_gpu = launch_kernel(kernel, input, phys, ...
            source_count, observation_count, false);
        wait(device);
        magnetic_seconds = toc(started);
    else
        magnetic_gpu = {};
    end
    if calculate_electric
        kernel = make_kernel(ptx_file, electric_entry, true, ...
            thread_count, observation_count, 'direct');
        wait(device);
        started = tic;
        electric_gpu = launch_kernel(kernel, input, phys, ...
            source_count, observation_count, true);
        wait(device);
        electric_seconds = toc(started);
    else
        electric_gpu = {};
    end

    gather_timer = tic;
    E = gather_field(electric_gpu);
    H = gather_field(magnetic_gpu);
    gather_seconds = toc(gather_timer);
    timing = struct('kernel_variant', lower(kernel_variant), ...
        'thread_count', thread_count, 'source_count', source_count, ...
        'observation_count', observation_count, ...
        'calculate_electric', calculate_electric, ...
        'calculate_magnetic', calculate_magnetic, ...
        'transfer_to_gpu_seconds', transfer_to_gpu_seconds, ...
        'electric_kernel_seconds', electric_seconds, ...
        'magnetic_kernel_seconds', magnetic_seconds, ...
        'kernel_seconds', electric_seconds + magnetic_seconds, ...
        'gather_seconds', gather_seconds, ...
        'total_seconds', transfer_to_gpu_seconds + electric_seconds + ...
            magnetic_seconds + gather_seconds);
end

function input = transfer_inputs(observation, source, current, count)
input = {gpuArray(observation(:, 1)), gpuArray(observation(:, 2)), ...
    gpuArray(observation(:, 3)), gpuArray(source(:, 1)), ...
    gpuArray(source(:, 2)), gpuArray(source(:, 3)), ...
    gpuArray(real(current(:, 1))), gpuArray(imag(current(:, 1))), ...
    gpuArray(real(current(:, 2))), gpuArray(imag(current(:, 2))), ...
    gpuArray(real(current(:, 3))), gpuArray(imag(current(:, 3))), ...
    gpuArray.zeros(count, 1, 'double')};
end

function kernel = make_kernel(ptx_file, entry_point, electric, ...
        thread_count, observation_count, variant)
prototype = [ ...
    'const double *, const double *, const double *, ', ...
    'const double *, const double *, const double *, ', ...
    'const double *, const double *, const double *, ', ...
    'const double *, const double *, const double *, double, '];
if electric, prototype = [prototype, 'double, ']; end
prototype = [prototype, 'int, int, double *, double *, double *, ', ...
    'double *, double *, double *'];
kernel = parallel.gpu.CUDAKernel(ptx_file, prototype, entry_point);
kernel.ThreadBlockSize = thread_count;
kernel.GridSize = ceil(observation_count/thread_count);
if strcmpi(variant, 'tiled'), kernel.SharedMemorySize = 9*thread_count*8; end
end

function output = launch_kernel(kernel, input, phys, source_count, ...
        observation_count, electric)
kernel_args = input(1:12);
kernel_args{end + 1} = double(phys.k);
if electric, kernel_args{end + 1} = double(2*pi*phys.f*phys.mu_0); end
kernel_args{end + 1} = int32(source_count);
kernel_args{end + 1} = int32(observation_count);
kernel_args = [kernel_args, repmat(input(13), 1, 6)];
output = cell(1, 6);
[output{1}, output{2}, output{3}, output{4}, output{5}, output{6}] = ...
    drd_bor_closed_green.native('call', 'backends/cuda/fp64_compat/po_cuda/POGreenCUDAMATLAB.m', kernel, kernel_args{:});
end

function field = gather_field(values)
if isempty(values), field = []; return; end
field = [complex(gather(values{1}), gather(values{2})), ...
    complex(gather(values{3}), gather(values{4})), ...
    complex(gather(values{5}), gather(values{6}))];
end

function validate_inputs(observation_points, source_points, ...
        source_current, source_weight, phys, kernel_variant, thread_count)
if ~isnumeric(observation_points) || size(observation_points, 2) ~= 3 || ...
        any(~isfinite(observation_points(:)))
    error('observation_points must be a finite N-by-3 matrix.');
end
if ~isnumeric(source_points) || size(source_points, 2) ~= 3 || ...
        any(~isfinite(source_points(:)))
    error('source_points must be a finite M-by-3 matrix.');
end
if ~isnumeric(source_current) || ...
        ~isequal(size(source_current), size(source_points)) || ...
        any(~isfinite(source_current(:)))
    error('source_current must match source_points.');
end
if ~isnumeric(source_weight) || numel(source_weight) ~= ...
        size(source_points, 1) || any(~isfinite(source_weight(:)))
    error('source_weight must have one finite value per source.');
end
if ~isstruct(phys) || ~all(isfield(phys, {'k', 'f', 'mu_0'})) || ...
        ~isscalar(phys.k) || ~isfinite(phys.k)
    error('phys.k, phys.f and phys.mu_0 are required.');
end
if ~(ischar(kernel_variant) || isstring(kernel_variant))
    error('kernel_variant must be text.');
end
if ~isscalar(thread_count) || ~isfinite(thread_count) || ...
        thread_count < 1 || thread_count ~= round(thread_count)
    error('thread_count must be a positive integer.');
end
end
