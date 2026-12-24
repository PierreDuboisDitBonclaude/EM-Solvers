function build_local_spherical_fp64_scaled()
%BUILD_LOCAL_SPHERICAL_FP64_SCALED Build OpenMP scaled-FP64 transfer.
root = fileparts(mfilename('fullpath'));
solver2 = fileparts(root);
vendor = drd_local.resource_path(solver2, 'vendor', 'QD');
includes = {strcat('-I', root), strcat('-I', vendor), ...
    strcat('-I', drd_local.resource_path(vendor, 'include'))};
if exist('OCTAVE_VERSION', 'builtin') ~= 0
    output = drd_local.resource_path(root, 'bin', 'octave');
    if ~exist(output, 'dir'), mkdir(output); end
    mkoctfile('--mex', '-O3', '-fopenmp', includes{:}, ...
        drd_local.resource_path(root, 'local_spherical_fp64_scaled_mex.cpp'), ...
        '-o', drd_local.resource_path(output, 'local_spherical_fp64_scaled_oct.mex'));
else
    output = drd_local.resource_path(root, 'bin', 'matlab');
    if ~exist(output, 'dir'), mkdir(output); end
    mex('-R2017b', 'COMPFLAGS=$COMPFLAGS /O2 /openmp', includes{:}, ...
        drd_local.resource_path(root, 'local_spherical_fp64_scaled_mex.cpp'), ...
        '-outdir', output, '-output', 'local_spherical_fp64_scaled_mex');
end
end
