function report = build_local_spherical_native()
%BUILD_LOCAL_SPHERICAL_NATIVE Build isolated high-order host adapters.

    root = fileparts(mfilename('fullpath'));
    source_dir = fullfile(root, 'src');
    is_octave = exist('OCTAVE_VERSION', 'builtin') ~= 0;
    if is_octave
        environment = 'Octave';
        output_dir = fullfile(root, 'bin', 'octave');
    else
        environment = 'MATLAB';
        output_dir = fullfile(root, 'bin', 'matlab');
    end
    if ~exist(output_dir, 'dir'), mkdir(output_dir); end

    sources = { ...
        'po_modal_interior_neumann_batch_mex.cpp', ...
        'po_modal_interior_regular_ring_mex.cpp', ...
        'swe_regular_radial_batch_mex.cpp', ...
        'swe_current_ring_mex.cpp', ...
        'swe_cuda_current_ring_mex.cpp'};
    names = { ...
        'po_modal_interior_neumann_batch_mex', ...
        'po_modal_interior_regular_ring_mex', ...
        'swe_regular_radial_batch_mex', ...
        'swe_current_ring_mex', ...
        'swe_cuda_current_ring_mex'};
    uses_openmp = [true, true, true, true, false];

    if is_octave
        running_bin = feval('__octave_config_info__', 'bindir');
        old_path = getenv('PATH');
        cleanup = onCleanup(@() setenv('PATH', old_path)); %#ok<NASGU>
        setenv('PATH', [running_bin pathsep old_path]);
    end
    for index = 1:numel(names)
        source_file = fullfile(source_dir, sources{index});
        if is_octave
            arguments = {'--mex', '-O3', ['-I' source_dir]};
            if uses_openmp(index)
                arguments = [arguments, {'-fopenmp', ...
                    '-DSWE_LOCK_OPENMP_RUNTIME'}]; %#ok<AGROW>
            end
            mkoctfile(arguments{:}, source_file, '-o', ...
                fullfile(output_dir, names{index}));
        elseif ispc
            arguments = {'-R2017b', '-O', ['-I' source_dir]};
            if uses_openmp(index)
                arguments = [arguments, {'-DSWE_LOCK_OPENMP_RUNTIME', ...
                    'COMPFLAGS=$COMPFLAGS /openmp'}]; %#ok<AGROW>
            end
            mex(arguments{:}, source_file, '-outdir', output_dir, ...
                '-output', names{index});
        else
            arguments = {'-R2017b', '-O', ['-I' source_dir]};
            if uses_openmp(index)
                arguments = [arguments, {'-DSWE_LOCK_OPENMP_RUNTIME', ...
                    'CXXFLAGS=$CXXFLAGS -fopenmp', ...
                    'LDFLAGS=$LDFLAGS -fopenmp'}]; %#ok<AGROW>
            end
            mex(arguments{:}, source_file, '-outdir', output_dir, ...
                '-output', names{index});
        end
    end

    addpath(output_dir);
    report = struct( ...
        'success', all(cellfun(@(name) exist(name, 'file') == 3, names)), ...
        'environment', environment, ...
        'output_directory', output_dir, ...
        'adapters', {names});
    disp(report);
end
