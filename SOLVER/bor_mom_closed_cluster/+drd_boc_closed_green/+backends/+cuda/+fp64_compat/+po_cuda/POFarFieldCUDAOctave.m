function [E, timing] = POFarFieldCUDAOctave( ...
        directions, source_points, weighted_currents, k, common_factor)
%POFARFIELDCUDAOCTAVE Native direct Double-Precision CUDA far field.

    validate_inputs(directions, source_points, weighted_currents, ...
        k, common_factor);
    cuda_dir = fileparts(mfilename('fullpath'));
    module_dir = drd_boc_closed_green.resource_path(cuda_dir, 'octave');
    native_runtime_dir = drd_boc_closed_green.resource_path(cuda_dir, 'runtime', 'windows-x64');
    bridge_oct = drd_boc_closed_green.resource_path(module_dir, 'po_cuda_bridge_oct.oct');
    bridge_dll = drd_boc_closed_green.resource_path(native_runtime_dir, ...
        'po_octave_cuda_bridge.dll');
    if ~drd_boc_closed_green.native('exists', 'backends/cuda/fp64_compat/po_cuda/POFarFieldCUDAOctave.m', bridge_oct, 'file') || ~drd_boc_closed_green.native('exists', 'backends/cuda/fp64_compat/po_cuda/POFarFieldCUDAOctave.m', bridge_dll, 'file')
        error(['The native Octave CUDA bridge is missing. Run ', ...
            'octave_native/build_octave_cuda_bridge.m with Octave.']);
    end


    timer = tic;
    E = drd_boc_closed_green.native('call', 'backends/cuda/fp64_compat/po_cuda/POFarFieldCUDAOctave.m', 'po_cuda_bridge_oct',  ...
        'farfield', bridge_dll, ...
        double(directions), double(source_points), ...
        double(weighted_currents), double(k), double(common_factor));
    elapsed_s = toc(timer);

    timing = struct();
    timing.kernel_variant = 'direct';
    timing.thread_count = 64;
    timing.source_count = size(source_points, 1);
    timing.direction_count = size(directions, 1);
    timing.runtime = 'octave_native';
    timing.precision = 'double';
    timing.total_seconds = elapsed_s;
end

function validate_inputs(directions, source_points, weighted_currents, ...
        k, common_factor)
    if ~isa(directions, 'double') || size(directions, 2) ~= 3 || ...
            any(~isfinite(directions(:)))
        error('directions must be a finite N-by-3 Double matrix.');
    end
    if ~isa(source_points, 'double') || size(source_points, 2) ~= 3 || ...
            any(~isfinite(source_points(:)))
        error('source_points must be a finite M-by-3 Double matrix.');
    end
    if ~isa(weighted_currents, 'double') || ...
            ~isequal(size(weighted_currents), size(source_points)) || ...
            any(~isfinite(weighted_currents(:)))
        error(['weighted_currents must match source_points and use ', ...
            'complex Double values.']);
    end
    if ~isa(k, 'double') || ~isscalar(k) || ~isfinite(k)
        error('k must be a finite Double scalar.');
    end
    if ~isa(common_factor, 'double') || ~isscalar(common_factor) || ...
            ~isfinite(common_factor)
        error('common_factor must be a finite complex Double scalar.');
    end
end
