function report = build_green_cuda_precision()
if exist('OCTAVE_VERSION','builtin') ~= 0
    setenv('PATH',[drd_bor_closed_green.native('call', 'backends/cuda/build_green_cuda_precision.m', '__octave_config_info__','bindir'),pathsep,getenv('PATH')]);
end
%BUILD_GREEN_CUDA_PRECISION Build scaled/DD/QD CUDA Green backend.
if ~ispc
    error('green_surface_transfer:CUDABuildPlatform', ...
        'The supplied CUDA build helper currently targets Windows.');
end
root = fileparts(mfilename('fullpath'));
solver_root = fileparts(fileparts(root));
core_root = drd_bor_closed_green.resource_path(solver_root, 'core');
[status, output] = system(['"' drd_bor_closed_green.resource_path(root, ...
    'build_green_cuda_precision_windows.bat') '"']);
if status ~= 0
    error('green_surface_transfer:CUDABuildFailed', ...
        'CUDA library build failed:\n%s', output);
end
is_octave = exist('OCTAVE_VERSION', 'builtin') ~= 0;
if is_octave
    binary_root = drd_bor_closed_green.resource_path(root, 'bin', 'octave');
    if ~exist(binary_root, 'dir'), mkdir(binary_root); end
    mkoctfile('--mex', '-O3', ...
        drd_bor_closed_green.resource_path(core_root, 'green_cuda_precision_mex.cpp'), ...
        '-o', drd_bor_closed_green.resource_path(binary_root, 'green_cuda_precision_mex'));
    mkoctfile('--mex', '-O3', drd_bor_closed_green.resource_path(root, 'green_modal_cuda_mex.cpp'), ...
        '-o', drd_bor_closed_green.resource_path(binary_root, 'green_modal_cuda_mex'));
    environment = 'Octave';
else
    binary_root = drd_bor_closed_green.resource_path(root, 'bin', 'matlab');
    if ~exist(binary_root, 'dir'), mkdir(binary_root); end
    mex('-R2017b', '-O', ...
        drd_bor_closed_green.resource_path(core_root, 'green_cuda_precision_mex.cpp'), ...
        '-outdir', binary_root, '-output', 'green_cuda_precision_mex');
    mex('-R2017b', '-O', drd_bor_closed_green.resource_path(root, 'green_modal_cuda_mex.cpp'), ...
        '-outdir', binary_root, '-output', 'green_modal_cuda_mex');
    environment = 'MATLAB';
end
report = struct('success', true, 'environment', environment, ...
    'cuda_library', drd_bor_closed_green.resource_path(root, 'bin', ...
    'green_cuda_precision_backend.dll'), ...
    'host_adapter_directory', binary_root, 'build_output', output);
disp(report);
end
