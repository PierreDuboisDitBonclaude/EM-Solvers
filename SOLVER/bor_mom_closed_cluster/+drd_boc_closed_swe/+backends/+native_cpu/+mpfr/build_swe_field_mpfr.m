function build_swe_field_mpfr()
%BUILD_SWE_FIELD_MPFR Build dynamically loaded scaled MPFR field backend.
root = fileparts(mfilename('fullpath'));
solver2 = fileparts(fileparts(fileparts(root)));
mpfr_include = drd_boc_closed_swe.resource_path(solver2, 'vendor', 'MPFR', 'include');
qd_include = drd_boc_closed_swe.resource_path(solver2, 'vendor', 'QD', 'include');
qd_backend = drd_boc_closed_swe.resource_path(root, '..', 'double_double');
includes = {strcat('-I', root), strcat('-I', qd_backend), ...
    strcat('-I', mpfr_include), strcat('-I', qd_include)};
if exist('OCTAVE_VERSION', 'builtin') ~= 0
    output = drd_boc_closed_swe.resource_path(root, 'bin', 'octave');
    if ~exist(output, 'dir'), mkdir(output); end
    octave_binary_root = mkoctfile('-p', 'BINDIR');
    setenv('PATH', [octave_binary_root, pathsep, getenv('PATH')]);
    setenv('PATH', [mkoctfile('-p', 'BINDIR'), pathsep, getenv('PATH')]);
    mkoctfile('--mex', '-O3', '-fopenmp', includes{:}, ...
        drd_boc_closed_swe.resource_path(root, 'swe_field_mpfr_mex.cpp'), ...
        '-o', drd_boc_closed_swe.resource_path(output, 'swe_field_mpfr_oct.mex'));
else
    output = drd_boc_closed_swe.resource_path(root, 'bin', 'matlab');
    if ~exist(output, 'dir'), mkdir(output); end
    mex('-R2017b', 'COMPFLAGS=$COMPFLAGS /O2 /openmp /fp:strict', includes{:}, ...
        drd_boc_closed_swe.resource_path(root, 'swe_field_mpfr_mex.cpp'), ...
        '-outdir', output, '-output', 'swe_field_mpfr_mex');
end
end
