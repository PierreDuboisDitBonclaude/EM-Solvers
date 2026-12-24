function report = build_swe_cuda()
%BUILD_SWE_CUDA Build the isolated SWE CUDA libraries and host adapters.

if ~ispc
    error('swe_native:cudaBuildPlatform', ...
        'The supplied CUDA build helper currently targets Windows.');
end
root = fileparts(mfilename('fullpath'));
script = drd_bor_closed_swe.resource_path(root, 'build_swe_cuda_windows.bat');
[status, output] = system(['"' script '"']);
if status ~= 0
    log_file = drd_bor_closed_swe.resource_path(root, 'cuda_build.log');
    if drd_bor_closed_swe.native('exists', 'backends/native_cpu/fp64_compat/swe_native/build_swe_cuda.m', log_file, 'file')
        output = [output newline fileread(log_file)]; %#ok<AGROW>
    end
    error('swe_native:cudaBuildFailed', 'CUDA build failed:\n%s', output);
end

native_report = drd_bor_closed_swe.backends.native_cpu.fp64_compat.swe_native.build_swe_native();
point_library = drd_bor_closed_swe.resource_path(root, 'bin', 'swe_cuda_backend.dll');
current_library = drd_bor_closed_swe.resource_path(root, 'bin', ...
    'swe_cuda_current_ring_backend.dll');
report = struct( ...
    'success', drd_bor_closed_swe.native('exists', 'backends/native_cpu/fp64_compat/swe_native/build_swe_cuda.m', point_library, 'file') == 2 && ...
        drd_bor_closed_swe.native('exists', 'backends/native_cpu/fp64_compat/swe_native/build_swe_cuda.m', current_library, 'file') == 2 && native_report.success, ...
    'point_library', point_library, ...
    'current_ring_library', current_library, ...
    'native_adapter', native_report, ...
    'build_output', output);
disp(report);
end
