function build_imported_swe_fp64_scaled()
%BUILD_IMPORTED_SWE_FP64_SCALED Build OpenMP scaled-FP64 sphere analyzer.
root = fileparts(mfilename('fullpath'));
solver2 = fileparts(fileparts(fileparts(root)));
vendor = drd_import.resource_path(solver2, 'vendor', 'QD');
includes = {strcat('-I', root), strcat('-I', vendor), ...
    strcat('-I', drd_import.resource_path(vendor, 'include'))};
if exist('OCTAVE_VERSION', 'builtin') ~= 0
    output = drd_import.resource_path(root, 'bin', 'octave');
    if ~exist(output, 'dir'), mkdir(output); end
    setenv('PATH', [mkoctfile('-p', 'BINDIR'), pathsep, getenv('PATH')]);
    mkoctfile('--mex', '-O3', '-fopenmp', includes{:}, ...
        drd_import.resource_path(root, 'imported_swe_fp64_scaled_mex.cpp'), ...
        '-o', drd_import.resource_path(output, 'imported_swe_fp64_scaled_oct.mex'));
else
    output = drd_import.resource_path(root, 'bin', 'matlab');
    if ~exist(output, 'dir'), mkdir(output); end
    mex('-R2017b', 'COMPFLAGS=$COMPFLAGS /O2 /openmp /fp:strict', includes{:}, ...
        drd_import.resource_path(root, 'imported_swe_fp64_scaled_mex.cpp'), ...
        '-outdir', output, '-output', 'imported_swe_fp64_scaled_mex');
end
end
