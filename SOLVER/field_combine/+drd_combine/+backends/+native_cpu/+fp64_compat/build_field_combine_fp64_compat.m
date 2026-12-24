function build_field_combine_fp64_compat()
%BUILD_FIELD_COMBINE_FP64_COMPAT Build the native OpenMP FP64 combiner.
build_backend('field_combine_fp64_compat_mex.cpp', ...
    'field_combine_fp64_compat_mex', 'field_combine_fp64_compat_oct.mex');
end

function build_backend(source_name, matlab_name, octave_name)
root = fileparts(mfilename('fullpath'));
source = drd_combine.resource_path(root, source_name);
if exist('OCTAVE_VERSION', 'builtin') ~= 0
    output = drd_combine.resource_path(root, 'bin', 'octave');
    if ~exist(output, 'dir'), mkdir(output); end
    mkoctfile('--mex', '-O3', '-fopenmp', source, ...
        '-o', drd_combine.resource_path(output, octave_name));
else
    output = drd_combine.resource_path(root, 'bin', 'matlab');
    if ~exist(output, 'dir'), mkdir(output); end
    compiler = mex.getCompilerConfigurations('C++', 'Selected');
    if ~isempty(compiler) && ~isempty(strfind(compiler.Manufacturer, 'Microsoft'))
        flags = {'COMPFLAGS=$COMPFLAGS /O2 /openmp /fp:precise'};
    else
        flags = {'CXXFLAGS=$CXXFLAGS -O3 -fopenmp -ffp-contract=off', ...
            'LDFLAGS=$LDFLAGS -fopenmp'};
    end
    mex('-R2017b', flags{:}, source, ...
        '-outdir', output, '-output', matlab_name);
end
end
