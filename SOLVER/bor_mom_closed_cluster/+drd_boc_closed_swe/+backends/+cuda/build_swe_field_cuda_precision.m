function report = build_swe_field_cuda_precision()
%BUILD_SWE_FIELD_CUDA_PRECISION Build scaled/DD/QD CUDA field synthesis.
if ~ispc
    error('swe_field:CUDABuildPlatform', ...
        'The supplied CUDA build helper currently targets Windows.');
end
root = fileparts(mfilename('fullpath'));
solver_root = fileparts(fileparts(root));
core_root = drd_boc_closed_swe.resource_path(solver_root, 'core');
[status, output] = system(['"' drd_boc_closed_swe.resource_path(root, ...
    'build_swe_field_cuda_precision_windows.bat') '"']);
if status ~= 0
    error('swe_field:CUDABuildFailed', ...
        'CUDA library build failed:\n%s', output);
end
if exist('OCTAVE_VERSION', 'builtin') ~= 0
    binary_root = drd_boc_closed_swe.resource_path(root, 'bin', 'octave');
    if exist(binary_root, 'dir') ~= 7, mkdir(binary_root); end
    octave_binary_root = mkoctfile('-p', 'BINDIR');
    setenv('PATH', [octave_binary_root, pathsep, getenv('PATH')]);
    mkoctfile('--mex', '-O3', ...
        drd_boc_closed_swe.resource_path(core_root, 'swe_field_cuda_precision_mex.cpp'), ...
        '-o', drd_boc_closed_swe.resource_path(binary_root, 'swe_field_cuda_precision_mex'));
    environment = 'Octave';
else
    binary_root = drd_boc_closed_swe.resource_path(root, 'bin', 'matlab');
    if exist(binary_root, 'dir') ~= 7, mkdir(binary_root); end
    mex('-R2017b', '-O', ...
        drd_boc_closed_swe.resource_path(core_root, 'swe_field_cuda_precision_mex.cpp'), ...
        '-outdir', binary_root, '-output', ...
        'swe_field_cuda_precision_mex');
    environment = 'MATLAB';
end
report = struct('success', true, 'environment', environment, ...
    'cuda_library', drd_boc_closed_swe.resource_path(root, 'bin', ...
    'swe_field_cuda_precision_backend.dll'), ...
    'host_adapter_directory', binary_root, 'build_output', output);
disp(report);
end
