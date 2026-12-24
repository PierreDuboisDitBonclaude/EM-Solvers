function report = build_swe_cuda()
%BUILD_SWE_CUDA Build the isolated SWE CUDA libraries and host adapters.

if ~ispc
    error('swe_native:cudaBuildPlatform', ...
        'The supplied CUDA build helper currently targets Windows.');
end
root = fileparts(mfilename('fullpath'));
script = fullfile(root, 'build_swe_cuda_windows.bat');
[status, output] = system(['"' script '"']);
if status ~= 0
    log_file = fullfile(root, 'cuda_build.log');
    if exist(log_file, 'file')
        output = [output newline fileread(log_file)]; %#ok<AGROW>
    end
    error('swe_native:cudaBuildFailed', 'CUDA build failed:\n%s', output);
end

native_report = build_swe_native();
point_library = fullfile(root, 'bin', 'swe_cuda_backend.dll');
current_library = fullfile(root, 'bin', ...
    'swe_cuda_current_ring_backend.dll');
report = struct( ...
    'success', exist(point_library, 'file') == 2 && ...
        exist(current_library, 'file') == 2 && native_report.success, ...
    'point_library', point_library, ...
    'current_ring_library', current_library, ...
    'native_adapter', native_report, ...
    'build_output', output);
disp(report);
end
