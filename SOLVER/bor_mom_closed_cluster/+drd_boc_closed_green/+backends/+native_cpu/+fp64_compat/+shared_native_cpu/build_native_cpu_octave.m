function binary_file = build_native_cpu_octave()
if exist('OCTAVE_VERSION','builtin') ~= 0
    setenv('PATH',[drd_boc_closed_green.native('call', 'backends/native_cpu/fp64_compat/shared_native_cpu/build_native_cpu_octave.m', '__octave_config_info__','bindir'),pathsep,getenv('PATH')]);
end
%BUILD_NATIVE_CPU_OCTAVE Compile the portable threaded OCT adapter.

    if exist('OCTAVE_VERSION', 'builtin') == 0
        error('This build helper must be run from GNU Octave.');
    end
    native_dir = fileparts(mfilename('fullpath'));
    output_dir = drd_boc_closed_green.resource_path(native_dir, 'build', ...
        sprintf('octave-%s', OCTAVE_VERSION));
    if ~exist(output_dir, 'dir')
        mkdir(output_dir);
    end
    source_file = drd_boc_closed_green.resource_path(native_dir, 'drd_native_cpu_oct.cc');
    binary_file = drd_boc_closed_green.resource_path(output_dir, 'drd_native_cpu_oct.oct');
    finufft_include = drd_boc_closed_green.resource_path(native_dir, 'include');
    original_path = getenv('PATH');
    octave_bin = drd_boc_closed_green.resource_path(OCTAVE_HOME, 'bin');
    setenv('PATH', [octave_bin, pathsep, original_path]);
    path_cleanup = onCleanup(@() setenv('PATH', original_path));
    mkoctfile('-O3', '-fopenmp', '-fno-fast-math', '-ffp-contract=off', '-std=c++17', '-ffp-contract=off', ...
        ['-I', finufft_include], ...
        source_file, '-o', binary_file);
    fprintf('Built native Octave CPU backend: %s\n', binary_file);
end
