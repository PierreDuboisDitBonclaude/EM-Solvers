function report = build_gaussian_cuda_precision()
if exist('OCTAVE_VERSION','builtin') ~= 0
    setenv('PATH',[drd_bor_closed_gaussian.native('call', 'backends/cuda/build_gaussian_cuda_precision.m', '__octave_config_info__','bindir'),pathsep,getenv('PATH')]);
end
%BUILD_GAUSSIAN_CUDA_PRECISION Build all CUDA Gaussian precisions.
if ~ispc
    error('gaussian_source:CUDABuildPlatform', ...
        'The supplied CUDA build helper currently targets Windows.');
end
root = fileparts(mfilename('fullpath'));
solver_root = fileparts(fileparts(root));
core_root = drd_bor_closed_gaussian.resource_path(solver_root, 'core');
[status, output] = system(['"' drd_bor_closed_gaussian.resource_path(root, ...
    'build_gaussian_cuda_precision_windows.bat') '"']);
if status ~= 0
    error('gaussian_source:CUDABuildFailed', ...
        'CUDA library build failed:\n%s', output);
end
is_octave = exist('OCTAVE_VERSION', 'builtin') ~= 0;
if is_octave
    binary_root = drd_bor_closed_gaussian.resource_path(root, 'bin', 'octave');
    if ~exist(binary_root, 'dir'), mkdir(binary_root); end
    octave_binary_root = mkoctfile('-p', 'BINDIR');
    setenv('PATH', [octave_binary_root, pathsep, getenv('PATH')]);
    mkoctfile('--mex', '-O3', ...
        drd_bor_closed_gaussian.resource_path(core_root, 'gaussian_cuda_precision_mex.cpp'), ...
        '-o', drd_bor_closed_gaussian.resource_path(binary_root, 'gaussian_cuda_precision_mex'));
    environment = 'Octave';
    mkoctfile('--mex','-O3',drd_bor_closed_gaussian.resource_path(root,'gaussian_precise_cuda_mex.cpp'), ...
        '-o',drd_bor_closed_gaussian.resource_path(binary_root,'gaussian_precise_cuda_mex'));
else
    binary_root = drd_bor_closed_gaussian.resource_path(root, 'bin', 'matlab');
    if ~exist(binary_root, 'dir'), mkdir(binary_root); end
    mex('-R2017b', '-O', ...
        drd_bor_closed_gaussian.resource_path(core_root, 'gaussian_cuda_precision_mex.cpp'), ...
        '-outdir', binary_root, '-output', ...
        'gaussian_cuda_precision_mex');
    environment = 'MATLAB';
    mex('-R2017b','-O',drd_bor_closed_gaussian.resource_path(root,'gaussian_precise_cuda_mex.cpp'), ...
        '-outdir',binary_root,'-output','gaussian_precise_cuda_mex');
end
report = struct('success', true, 'environment', environment, ...
    'cuda_library', drd_bor_closed_gaussian.resource_path(root, 'bin', ...
    'gaussian_cuda_precision_backend.dll'), ...
    'host_adapter_directory', binary_root, 'build_output', output);
disp(report);
end
