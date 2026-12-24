function build_local_spherical_mpfr()
%BUILD_LOCAL_SPHERICAL_MPFR Build dynamically loaded MPFR local transfer.
root = fileparts(mfilename('fullpath'));
solver2 = fileparts(root);
mpfr_include = drd_local.resource_path(solver2, 'vendor', 'MPFR', 'include');
qd_include = drd_local.resource_path(solver2, 'vendor', 'QD', 'include');
includes = {strcat('-I', root), ...
    strcat('-I', mpfr_include), strcat('-I', qd_include)};
if exist('OCTAVE_VERSION', 'builtin') ~= 0
    output = drd_local.resource_path(root, 'bin', 'octave');
    if ~exist(output, 'dir'), mkdir(output); end
    mkoctfile('--mex', '-O3', '-fopenmp', includes{:}, ...
        drd_local.resource_path(root, 'local_spherical_mpfr_mex.cpp'), ...
        '-o', drd_local.resource_path(output, 'local_spherical_mpfr_oct.mex'));
else
    output = drd_local.resource_path(root, 'bin', 'matlab');
    if ~exist(output, 'dir'), mkdir(output); end
    mex('-R2017b', 'COMPFLAGS=$COMPFLAGS /O2 /openmp', includes{:}, ...
        drd_local.resource_path(root, 'local_spherical_mpfr_mex.cpp'), ...
        '-outdir', output, '-output', 'local_spherical_mpfr_mex');
end
end
