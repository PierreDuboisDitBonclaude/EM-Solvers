function build_swe_field_fp64_scaled()
%BUILD_SWE_FIELD_FP64_SCALED Build the OpenMP scaled-FP64 field backend.
root = fileparts(mfilename('fullpath'));
solver2 = fileparts(fileparts(fileparts(root)));
vendor = drd_bor_closed_swe.resource_path(solver2, 'vendor', 'QD');
includes = {strcat('-I', root), strcat('-I', vendor), ...
    strcat('-I', drd_bor_closed_swe.resource_path(vendor, 'include'))};
if exist('OCTAVE_VERSION', 'builtin') ~= 0
    output = drd_bor_closed_swe.resource_path(root, 'bin', 'octave');
    if ~exist(output, 'dir'), mkdir(output); end
    setenv('PATH', [mkoctfile('-p', 'BINDIR'), pathsep, getenv('PATH')]);
    mkoctfile('--mex', '-O3', '-fopenmp', includes{:}, ...
        drd_bor_closed_swe.resource_path(root, 'swe_field_fp64_scaled_mex.cpp'), ...
        '-o', drd_bor_closed_swe.resource_path(output, 'swe_field_fp64_scaled_oct.mex'));
else
    output = drd_bor_closed_swe.resource_path(root, 'bin', 'matlab');
    if ~exist(output, 'dir'), mkdir(output); end
    mex('-R2017b', 'COMPFLAGS=$COMPFLAGS /O2 /openmp /fp:strict', includes{:}, ...
        drd_bor_closed_swe.resource_path(root, 'swe_field_fp64_scaled_mex.cpp'), ...
        '-outdir', output, '-output', 'swe_field_fp64_scaled_mex');
end
end
