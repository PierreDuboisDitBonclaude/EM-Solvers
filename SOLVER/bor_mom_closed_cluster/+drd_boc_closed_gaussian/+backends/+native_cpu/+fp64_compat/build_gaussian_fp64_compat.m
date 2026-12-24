function build_gaussian_fp64_compat()
if exist('OCTAVE_VERSION','builtin') ~= 0
    setenv('PATH',[drd_boc_closed_gaussian.native('call', 'backends/native_cpu/fp64_compat/build_gaussian_fp64_compat.m', '__octave_config_info__','bindir'),pathsep,getenv('PATH')]);
end
%BUILD_GAUSSIAN_FP64_COMPAT Build solver-local OpenMP Gaussian backend.
root = fileparts(mfilename('fullpath'));
source = drd_boc_closed_gaussian.resource_path(root, 'gaussian_fp64_compat_mex.cpp');
if exist('OCTAVE_VERSION', 'builtin') ~= 0
    output = drd_boc_closed_gaussian.resource_path(root, 'bin', 'octave');
    if ~exist(output, 'dir'), mkdir(output); end
    octave_binary_root = drd_boc_closed_gaussian.native('call', 'backends/native_cpu/fp64_compat/build_gaussian_fp64_compat.m', '__octave_config_info__','bindir');
    setenv('PATH', [octave_binary_root, pathsep, getenv('PATH')]);
    mkoctfile('--mex', '-O3', '-fopenmp', '-fno-fast-math', '-ffp-contract=off', source, ...
        '-o', drd_boc_closed_gaussian.resource_path(output, 'gaussian_fp64_compat_oct.mex'));
else
    output = drd_boc_closed_gaussian.resource_path(root, 'bin', 'matlab');
    if ~exist(output, 'dir'), mkdir(output); end
    mex('-R2017b', 'COMPFLAGS=$COMPFLAGS /O2 /openmp /fp:strict', source, ...
        '-outdir', output, '-output', 'gaussian_fp64_compat_mex');
end
end
