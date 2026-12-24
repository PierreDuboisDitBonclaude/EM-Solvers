function build_green_mpfr()
if exist('OCTAVE_VERSION','builtin') ~= 0
    setenv('PATH',[drd_boc_closed_green.native('call', 'backends/native_cpu/mpfr/build_green_mpfr.m', '__octave_config_info__','bindir'),pathsep,getenv('PATH')]);
end
%BUILD_GREEN_MPFR Build direct and Modal Ring OpenMP MPFR backends.
root = fileparts(mfilename('fullpath'));
include = drd_boc_closed_green.resource_path(root, 'include');
if exist('OCTAVE_VERSION', 'builtin') ~= 0
    output = drd_boc_closed_green.resource_path(root, 'bin', 'octave');
    if ~exist(output, 'dir'), mkdir(output); end
    compile_octave(root, include, output, ...
        'green_modal_mpfr_mex.cpp', 'green_modal_mpfr_oct.mex');
else
    output = drd_boc_closed_green.resource_path(root, 'bin', 'matlab');
    if ~exist(output, 'dir'), mkdir(output); end
    compile_matlab(root, include, output, ...
        'green_modal_mpfr_mex.cpp', 'green_modal_mpfr_mex');
end
end

function compile_octave(root, include, output, source, target)
mkoctfile('--mex', '-O3', '-fopenmp', '-fno-fast-math', '-ffp-contract=off', ['-I' root], ['-I' include], ...
    drd_boc_closed_green.resource_path(root, source), '-o', drd_boc_closed_green.resource_path(output, target));
end

function compile_matlab(root, include, output, source, target)
mex('-R2017b', 'COMPFLAGS=$COMPFLAGS /O2 /openmp /fp:strict', ...
    ['-I' root], ['-I' include], drd_boc_closed_green.resource_path(root, source), ...
    '-outdir', output, '-output', target);
end
