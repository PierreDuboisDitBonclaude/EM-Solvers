function report = build_farfield_cuda_precision()
%BUILD_FARFIELD_CUDA_PRECISION Compatibility alias for the active CUDA build.
root = fileparts(mfilename('fullpath'));

clear build_direct_transport_cuda
output = evalc('build_direct_transport_cuda();');
if exist('OCTAVE_VERSION', 'builtin')
    environment = 'Octave';
    binary_root = drd_farfield.resource_path(root, 'bin', 'octave');
else
    environment = 'MATLAB';
    binary_root = drd_farfield.resource_path(root, 'bin', 'matlab');
end
extension = '.so';
if ispc, extension = '.dll'; end
report = struct('success', true, 'environment', environment, ...
    'cuda_library', drd_farfield.resource_path(root, 'bin', ...
    ['farfield_from_currents_transport_cuda' extension]), ...
    'host_adapter_directory', binary_root, 'build_output', output, ...
    'precision_transport_built', true);
disp(report);
end
