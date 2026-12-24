function report = build_imported_swe_cuda()
%BUILD_IMPORTED_SWE_CUDA Build the native CUDA FP64 projection library.

if ~ispc
    error('imported_swe_native:CUDAPlatform', ...
        'The supplied CUDA helper currently targets Windows.');
end
root = fileparts(mfilename('fullpath'));
script = drd_import.resource_path(root, 'build_imported_swe_cuda_windows.bat');
[status, output] = system(['"' script '"']);
if status ~= 0
    log_file = drd_import.resource_path(root, 'cuda_build.log');
    if drd_import.native('exists', 'backends/native_cpu/fp64_compat/imported_swe_native/build_imported_swe_cuda.m', log_file, 'file') == 2
        output = [output newline fileread(log_file)]; %#ok<AGROW>
    end
    error('imported_swe_native:CUDABuild', 'CUDA build failed:\n%s', output);
end
native = drd_import.backends.native_cpu.fp64_compat.imported_swe_native.build_imported_swe_native();
library = drd_import.resource_path(root, 'bin', 'imported_swe_cuda_backend.dll');
build_artifacts = {drd_import.resource_path(root, 'cuda_build.log'), ...
    drd_import.resource_path(root, 'bin', 'imported_swe_cuda_backend.exp'), ...
    drd_import.resource_path(root, 'bin', 'imported_swe_cuda_backend.lib')};
for index = 1:numel(build_artifacts)
    if drd_import.native('exists', 'backends/native_cpu/fp64_compat/imported_swe_native/build_imported_swe_cuda.m', build_artifacts{index}, 'file') == 2
        if exist('OCTAVE_VERSION', 'builtin') ~= 0
            unlink(build_artifacts{index});
        else
            delete(build_artifacts{index});
        end
    end
end
report = struct('success', drd_import.native('exists', 'backends/native_cpu/fp64_compat/imported_swe_native/build_imported_swe_cuda.m', library, 'file') == 2 && native.success, ...
    'library', library, 'native_adapter', native, 'build_output', output);
disp(report);
end
