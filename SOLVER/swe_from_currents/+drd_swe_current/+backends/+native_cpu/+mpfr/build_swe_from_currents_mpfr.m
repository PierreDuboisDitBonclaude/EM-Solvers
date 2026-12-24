function build_swe_from_currents_mpfr()
%BUILD_SWE_FROM_CURRENTS_MPFR Build dynamically loaded MPFR projector.
root = fileparts(mfilename('fullpath'));
solver2 = fileparts(root);
mpfr_include = drd_swe_current.resource_path(solver2, 'vendor', 'MPFR', 'include');
qd_include = drd_swe_current.resource_path(solver2, 'vendor', 'QD', 'include');
qd_backend = drd_swe_current.resource_path(root, '..', 'double_double');
includes = {strcat('-I', root), strcat('-I', qd_backend), ...
    strcat('-I', mpfr_include), strcat('-I', qd_include)};
if exist('OCTAVE_VERSION', 'builtin') ~= 0
    output = drd_swe_current.resource_path(root, 'bin', 'octave');
    if ~exist(output, 'dir'), mkdir(output); end
    mkoctfile('--mex', '-O3', '-fopenmp', includes{:}, ...
        drd_swe_current.resource_path(root, 'swe_from_currents_mpfr_mex.cpp'), ...
        '-o', drd_swe_current.resource_path(output, 'swe_from_currents_mpfr_oct.mex'));
else
    output = drd_swe_current.resource_path(root, 'bin', 'matlab');
    if ~exist(output, 'dir'), mkdir(output); end
    mex('-R2017b', 'COMPFLAGS=$COMPFLAGS /O2 /openmp', includes{:}, ...
        drd_swe_current.resource_path(root, 'swe_from_currents_mpfr_mex.cpp'), ...
        '-outdir', output, '-output', 'swe_from_currents_mpfr_mex');
end
end
