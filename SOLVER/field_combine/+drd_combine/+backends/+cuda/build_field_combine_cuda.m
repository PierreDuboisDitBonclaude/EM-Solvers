function report = build_field_combine_cuda()
%BUILD_FIELD_COMBINE_CUDA Build CUDA library and MATLAB/Octave host adapter.
if ~ispc
    error('field_combine:CUDABuildPlatform', ...
        'The supplied CUDA build helper currently targets Windows.');
end
root = fileparts(mfilename('fullpath'));
solver_root = fileparts(fileparts(root));
core_root = drd_combine.resource_path(solver_root, 'core');
[status, output] = system(['"' drd_combine.resource_path(root, ...
    'build_field_combine_cuda_windows.bat') '"']);
if status ~= 0
    error('field_combine:CUDABuildFailed', ...
        'CUDA library build failed:\n%s', output);
end
is_octave = exist('OCTAVE_VERSION', 'builtin') ~= 0;
if is_octave
    binary_root = drd_combine.resource_path(root, 'bin', 'octave');
    if ~exist(binary_root, 'dir'), mkdir(binary_root); end
    mkoctfile('--mex', '-O3', ...
        drd_combine.resource_path(core_root, 'field_combine_cuda_mex.cpp'), ...
        '-o', drd_combine.resource_path(binary_root, 'field_combine_cuda_mex'));
    environment = 'Octave';
else
    binary_root = drd_combine.resource_path(root, 'bin', 'matlab');
    if ~exist(binary_root, 'dir'), mkdir(binary_root); end
    mex('-R2017b', '-O', ...
        drd_combine.resource_path(core_root, 'field_combine_cuda_mex.cpp'), ...
        '-outdir', binary_root, '-output', 'field_combine_cuda_mex');
    environment = 'MATLAB';
end
report = struct('success', true, 'environment', environment, ...
    'cuda_library', drd_combine.resource_path(root, 'bin', ...
    'field_combine_cuda_backend.dll'), ...
    'host_adapter_directory', binary_root, 'build_output', output);

clear build_direct_transport_cuda
drd_combine.backends.cuda.build_direct_transport_cuda();
report.precision_transport_built=true;
disp(report);
end
