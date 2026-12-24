function report = build_swe_native()
%BUILD_SWE_NATIVE Build the isolated SWE host adapters.

root = fileparts(mfilename('fullpath'));
source_dir = drd_boc_closed_swe.resource_path(root, 'src');
is_octave = exist('OCTAVE_VERSION', 'builtin') ~= 0;
if is_octave
    environment = 'Octave';
    output_dir = drd_boc_closed_swe.resource_path(root, 'bin', 'octave');
else
    environment = 'MATLAB';
    output_dir = drd_boc_closed_swe.resource_path(root, 'bin', 'matlab');
end
if ~exist(output_dir, 'dir')
    mkdir(output_dir);
end

sources = { ...
    'swe_regular_radial_batch_mex.cpp', ...
    'swe_current_ring_mex.cpp', ...
    'swe_evaluate_points_mex.cpp', ...
    'swe_evaluate_points_mex.cpp', ...
    'swe_cuda_current_ring_mex.cpp', ...
    'swe_cuda_points_mex.cpp'};
names = { ...
    'swe_regular_radial_batch_mex', ...
    'swe_current_ring_mex', ...
    'swe_evaluate_points_mex', ...
    'swe_evaluate_points_serial_mex', ...
    'swe_cuda_current_ring_mex', ...
    'swe_cuda_points_mex'};
uses_openmp = [true, true, true, false, false, false];

if is_octave
    running_bin = drd_boc_closed_swe.native('call', 'backends/native_cpu/fp64_compat/swe_native/build_swe_native.m', '__octave_config_info__', 'bindir');
    old_path = getenv('PATH');
    cleanup = onCleanup(@() setenv('PATH', old_path)); %#ok<NASGU>
    setenv('PATH', [running_bin pathsep old_path]);
end

for index = 1:numel(names)
    source_file = drd_boc_closed_swe.resource_path(source_dir, sources{index});
    if is_octave
        arguments = {'--mex', '-O3', ['-I' source_dir]};
        if uses_openmp(index)
            arguments = [arguments, {'-fopenmp', ...
                '-DSWE_LOCK_OPENMP_RUNTIME'}]; %#ok<AGROW>
        elseif strcmp(names{index}, 'swe_evaluate_points_serial_mex')
            arguments = [arguments, {'-DSWE_DISABLE_OPENMP'}]; %#ok<AGROW>
        end
        mkoctfile(arguments{:}, source_file, '-o', ...
            drd_boc_closed_swe.resource_path(output_dir, names{index}));
    elseif ispc
        arguments = {'-R2017b', '-O', ['-I' source_dir]};
        if uses_openmp(index)
            arguments = [arguments, {'-DSWE_LOCK_OPENMP_RUNTIME', ...
                'COMPFLAGS=$COMPFLAGS /openmp'}]; %#ok<AGROW>
        elseif strcmp(names{index}, 'swe_evaluate_points_serial_mex')
            arguments = [arguments, {'-DSWE_DISABLE_OPENMP'}]; %#ok<AGROW>
        end
        mex(arguments{:}, source_file, '-outdir', output_dir, ...
            '-output', names{index});
    else
        arguments = {'-R2017b', '-O', ['-I' source_dir]};
        if uses_openmp(index)
            arguments = [arguments, {'-DSWE_LOCK_OPENMP_RUNTIME', ...
                'CXXFLAGS=$CXXFLAGS -fopenmp', ...
                'LDFLAGS=$LDFLAGS -fopenmp'}]; %#ok<AGROW>
        elseif strcmp(names{index}, 'swe_evaluate_points_serial_mex')
            arguments = [arguments, {'-DSWE_DISABLE_OPENMP'}]; %#ok<AGROW>
        end
        mex(arguments{:}, source_file, '-outdir', output_dir, ...
            '-output', names{index});
    end
end


report = struct( ...
    'success', all(cellfun(@(name) drd_boc_closed_swe.native('exists', 'backends/native_cpu/fp64_compat/swe_native/build_swe_native.m', name, 'file') == 3, names)), ...
    'environment', environment, ...
    'output_directory', output_dir, ...
    'adapters', {names}, ...
    'openmp_requested', true);
disp(report);
end
