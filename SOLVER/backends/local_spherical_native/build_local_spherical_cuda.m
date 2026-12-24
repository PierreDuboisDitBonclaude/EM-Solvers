function report = build_local_spherical_cuda()
%BUILD_LOCAL_SPHERICAL_CUDA Build CUDA projection and all host adapters.

    if ~ispc
        error('local_spherical_native:cudaBuildPlatform', ...
            'The supplied CUDA build helper currently targets Windows.');
    end
    root = fileparts(mfilename('fullpath'));
    script = fullfile(root, 'build_local_spherical_cuda_windows.bat');
    [status, output] = system(['"' script '"']);
    if status ~= 0
        log_file = fullfile(root, 'cuda_build.log');
        if exist(log_file, 'file')
            output = [output newline fileread(log_file)]; %#ok<AGROW>
        end
        error('local_spherical_native:cudaBuildFailed', ...
            'CUDA build failed:\n%s', output);
    end
    native_report = build_local_spherical_native();
    library = fullfile(root, 'bin', ...
        'swe_cuda_current_ring_backend.dll');
    report = struct('success', exist(library, 'file') == 2 && ...
        native_report.success, 'cuda_library', library, ...
        'native_adapter', native_report, 'build_output', output);
    disp(report);
end
