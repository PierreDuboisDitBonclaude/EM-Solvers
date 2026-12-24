function binary_dir = swe_native_activate()
%SWE_NATIVE_ACTIVATE Add the matching isolated SWE binary directory.

persistent activated_dir
root = fileparts(mfilename('fullpath'));
if exist('OCTAVE_VERSION', 'builtin') ~= 0
    binary_dir = drd_bor_closed_swe.resource_path(root, 'bin', 'octave');
else
    binary_dir = drd_bor_closed_swe.resource_path(root, 'bin', 'matlab');
end
if exist(binary_dir, 'dir') == 0
    error('swe_native_activate:BinaryDirectory', ...
        'The SWE native binary directory is missing.');
end
if isempty(activated_dir) || ~strcmp(activated_dir, binary_dir) || ...
        drd_bor_closed_swe.native('exists', 'backends/native_cpu/fp64_compat/swe_native/swe_native_activate.m', 'swe_evaluate_points_serial_mex', 'file') ~= 3

    activated_dir = binary_dir;
end
end
