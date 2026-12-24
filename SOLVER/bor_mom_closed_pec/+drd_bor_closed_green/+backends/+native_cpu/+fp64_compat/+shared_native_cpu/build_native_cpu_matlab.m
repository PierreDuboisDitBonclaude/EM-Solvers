function binary_file = build_native_cpu_matlab()
if exist('OCTAVE_VERSION','builtin') ~= 0
    setenv('PATH',[drd_bor_closed_green.native('call', 'backends/native_cpu/fp64_compat/shared_native_cpu/build_native_cpu_matlab.m', '__octave_config_info__','bindir'),pathsep,getenv('PATH')]);
end
%BUILD_NATIVE_CPU_MATLAB Compile the portable threaded MEX adapter.

    if exist('OCTAVE_VERSION', 'builtin') ~= 0
        error('This build helper must be run from MATLAB.');
    end
    native_dir = fileparts(mfilename('fullpath'));
    output_dir = drd_bor_closed_green.resource_path(native_dir, 'build', 'matlab');
    if ~exist(output_dir, 'dir')
        mkdir(output_dir);
    end
    source_file = drd_bor_closed_green.resource_path(native_dir, 'drd_native_cpu_mex.cpp');
    if ispc
        mex('-R2018a', '-O', 'COMPFLAGS=$COMPFLAGS /O2 /openmp /fp:strict', ...
            '-outdir', output_dir, '-output', 'drd_native_cpu_mex', ...
            source_file);
    else
        mex('-R2018a', '-O', ...
            'CXXFLAGS=$CXXFLAGS -O3 -std=c++17 -ffp-contract=off', ...
            '-outdir', output_dir, ...
            '-output', 'drd_native_cpu_mex', source_file);
    end
    binary_file = drd_bor_closed_green.resource_path(output_dir, ...
        ['drd_native_cpu_mex.', mexext]);
    fprintf('Built native MATLAB CPU backend: %s\n', binary_file);
end
