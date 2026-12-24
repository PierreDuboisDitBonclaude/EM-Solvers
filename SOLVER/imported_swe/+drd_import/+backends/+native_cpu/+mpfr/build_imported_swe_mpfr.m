function build_imported_swe_mpfr()
%BUILD_IMPORTED_SWE_MPFR Build dynamically loaded MPFR sphere analyzer.
root = fileparts(mfilename('fullpath'));
solver2 = fileparts(fileparts(fileparts(root)));
mpfr_include = drd_import.resource_path(solver2, 'vendor', 'MPFR', 'include');
qd_include = drd_import.resource_path(solver2, 'vendor', 'QD', 'include');
includes = {strcat('-I', root), ...
    strcat('-I', mpfr_include), strcat('-I', qd_include)};
if exist('OCTAVE_VERSION', 'builtin') ~= 0
    output = drd_import.resource_path(root, 'bin', 'octave');
    if ~exist(output, 'dir'), mkdir(output); end
    setenv('PATH', [mkoctfile('-p', 'BINDIR'), pathsep, getenv('PATH')]);
    mkoctfile('--mex', '-O3', '-fopenmp', includes{:}, ...
        drd_import.resource_path(root, 'imported_swe_mpfr_mex.cpp'), ...
        '-o', drd_import.resource_path(output, 'imported_swe_mpfr_oct.mex'));
else
    output = drd_import.resource_path(root, 'bin', 'matlab');
    if ~exist(output, 'dir'), mkdir(output); end
    mex('-R2017b', 'COMPFLAGS=$COMPFLAGS /O2 /openmp /fp:strict', includes{:}, ...
        drd_import.resource_path(root, 'imported_swe_mpfr_mex.cpp'), ...
        '-outdir', output, '-output', 'imported_swe_mpfr_mex');
end
end
