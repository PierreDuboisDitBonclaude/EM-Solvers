function report = build_local_spherical_cuda()
%BUILD_LOCAL_SPHERICAL_CUDA Build CUDA projection and all host adapters.

    if ~ispc
        error('local_spherical_native:cudaBuildPlatform', ...
            'The supplied CUDA build helper currently targets Windows.');
    end
    root = fileparts(mfilename('fullpath'));
    script = drd_local.resource_path(root, 'build_local_spherical_cuda_windows.bat');
    [status, output] = system(['"' script '"']);
    if status ~= 0
        log_file = drd_local.resource_path(root, 'cuda_build.log');
        if drd_local.native('exists', 'backends/native_cpu/fp64_compat/local_spherical_native/build_local_spherical_cuda.m', log_file, 'file')
            output = [output newline fileread(log_file)]; %#ok<AGROW>
        end
        error('local_spherical_native:cudaBuildFailed', ...
            'CUDA build failed:\n%s', output);
    end
    native_report = drd_local.backends.native_cpu.fp64_compat.local_spherical_native.build_local_spherical_native();
    library = drd_local.resource_path(root, 'bin', ...
        'swe_cuda_current_ring_backend.dll');
    report = struct('success', drd_local.native('exists', 'backends/native_cpu/fp64_compat/local_spherical_native/build_local_spherical_cuda.m', library, 'file') == 2 && ...
        native_report.success, 'cuda_library', library, ...
        'native_adapter', native_report, 'build_output', output);
    disp(report);
end
