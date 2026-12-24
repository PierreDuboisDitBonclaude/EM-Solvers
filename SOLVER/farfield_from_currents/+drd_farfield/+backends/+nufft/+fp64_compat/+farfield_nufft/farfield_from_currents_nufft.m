function [E, detail] = farfield_from_currents_nufft( ...
        xyz, current, weight, direction, phys, radius, options)
%FARFIELD_FROM_CURRENTS_NUFFT Type-3 FINUFFT/cuFINUFFT backend.

backend = lower(strtrim(char(value(options, 'nufft_backend', 'cpu'))));
tolerance = double(value(options, 'nufft_tolerance', 1e-12));
if strcmp(backend, 'gpu')
    upsampling = double(value(options, 'nufft_upsampling_factor', 1.25));
else
    upsampling = double(value(options, 'nufft_upsampling_factor', 2.0));
end
thread_count = round(double(value(options, 'worker_count', 1)));
rotate_groups = logical(value(options, 'nufft_rotate_cut_groups', false));
group_ids = value(options, 'nufft_cut_group_id', ...
    ones(size(direction, 1), 1));
cut_frame = rotation_value(options, 'nufft_cut_frame_rotation_local_to_global');
group_ids = double(group_ids(:));
if numel(group_ids) ~= size(direction, 1)
    error('farfield_from_currents_nufft:Groups', ...
        'nufft_cut_group_id must assign every direction.');
end
weighted_current = bsxfun(@times, complex(double(current)), double(weight(:)));
factor = -1i .* (2 .* pi .* double(phys.f)) .* double(phys.mu_0) .* ...
    exp(-1i .* double(phys.k) .* double(radius)) ./ ...
    (4 .* pi .* double(radius));

if exist('OCTAVE_VERSION', 'builtin') == 0
    [E, timing, diagnostics] = drd_farfield.backends.nufft.fp64_compat.farfield_nufft.POFarFieldNUFFTMATLAB( ...
        double(direction), double(xyz), weighted_current, ...
        double(phys.k), factor, backend, tolerance, upsampling, ...
        group_ids, thread_count, rotate_groups, cut_frame);
    detail = timing;
    detail.diagnostics = diagnostics;
    detail.implementation = [backend, '_type3_nufft'];
    detail.cut_group_count = diagnostics.cut_group_count;
    detail.rotate_cut_groups = diagnostics.rotate_cut_groups;
    detail.cut_frame_rotation_local_to_global = ...
        diagnostics.cut_frame_rotation_local_to_global;
    return;
end

target_frequency = double(phys.k) .* double(direction);
raw = complex(zeros(size(direction)));
groups = unique(group_ids, 'stable');
group_seconds = zeros(numel(groups), 1);
for group_index = 1:numel(groups)
    rows = group_ids == groups(group_index);
    source_xyz = double(xyz);
    frequency = target_frequency(rows, :);
    if rotate_groups
        [source_xyz, frequency] = rotate_cut(source_xyz, frequency, cut_frame);
    end
    started = tic;
    if strcmp(backend, 'cpu')
        raw(rows, :) = cpu_transform(source_xyz, weighted_current, ...
            frequency, tolerance, upsampling, thread_count);
    elseif strcmp(backend, 'gpu')
        raw(rows, :) = gpu_transform(source_xyz, weighted_current, ...
            frequency, tolerance, upsampling);
    else
        error('farfield_from_currents_nufft:Backend', ...
            'nufft_backend must be cpu or gpu.');
    end
    group_seconds(group_index) = toc(started);
end
radial = sum(raw .* direction, 2);
E = factor .* (raw - bsxfun(@times, radial, direction));
detail = struct('implementation', [backend, '_type3_nufft'], ...
    'precision', 'fp64', 'tolerance', tolerance, ...
    'upsampling_factor', upsampling, 'thread_count', thread_count, ...
    'cut_group_count', numel(groups), ...
    'rotate_cut_groups', rotate_groups, ...
    'cut_frame_rotation_local_to_global', cut_frame, ...
    'group_seconds', group_seconds);
end

function raw = cpu_transform(xyz, weighted, frequency, tolerance, upsampling, threads)
backend_dir = fileparts(mfilename('fullpath'));

runtime_file = drd_farfield.resource_path(backend_dir, 'runtime', 'windows-x64', ...
    'finufft.dll');
raw = drd_farfield.backends.nufft.fp64_compat.farfield_nufft.native_cpu_call('nufft3', double(xyz), complex(double(weighted)), ...
    double(frequency), double(tolerance), double(upsampling), ...
    double(threads), runtime_file);
end

function raw = gpu_transform(xyz, weighted, frequency, tolerance, upsampling)
backend_dir = fileparts(mfilename('fullpath'));
module_dir = drd_farfield.resource_path(backend_dir, 'octave');
bridge_dll = drd_farfield.resource_path(backend_dir, 'runtime', 'windows-x64', ...
    'po_octave_cuda_bridge.dll');

raw = drd_farfield.native('call', 'backends/nufft/fp64_compat/farfield_nufft/farfield_from_currents_nufft.m', 'po_cuda_bridge_oct', 'nufft3', bridge_dll, double(xyz), ...
    complex(double(weighted)), double(frequency), ...
    double(tolerance), double(upsampling));
end

function [xyz, frequency] = rotate_cut(xyz, frequency, rotation_local_to_global)
% Express phase coordinates in the FarCut frame before the azimuthal reduction.
xyz = xyz * rotation_local_to_global;
frequency = frequency * rotation_local_to_global;
transverse = hypot(frequency(:, 1), frequency(:, 2));
[~, index] = max(transverse);
if transverse(index) == 0
    azimuth = 0;
else
    azimuth = atan2(frequency(index, 2), frequency(index, 1));
end
c = cos(azimuth); s = sin(azimuth);
rotation = [c,s,0;-s,c,0;0,0,1];
xyz = xyz * rotation.';
frequency = frequency * rotation.';
scale = max(1, max(abs(frequency(:))));
if max(abs(frequency(:, 2))) > 1e-11 .* scale
    error('farfield_from_currents_nufft:CutGroup', ...
        'A rotated cut group must have one constant azimuth.');
end
frequency(:, 2) = 0;
end

function result = rotation_value(options, name)
result = double(value(options, name, eye(3)));
if ~isequal(size(result), [3, 3]) || any(~isfinite(result(:))) || ...
        norm(result.' * result - eye(3), 'fro') > 1e-10 || det(result) <= 0
    error('farfield_from_currents_nufft:CutFrame', ...
        'The FarCut frame must be a proper orthonormal rotation.');
end
end

function result = value(options, name, fallback)
result = fallback;
if isstruct(options) && isfield(options, name) && ~isempty(options.(name))
    result = options.(name);
end
end
