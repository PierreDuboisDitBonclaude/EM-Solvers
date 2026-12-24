function binary_file = build_octave()
%BUILD_OCTAVE Build the closed-PEC modal BoR-MoM OCT backend.
    if exist('OCTAVE_VERSION', 'builtin') == 0
        error('Run this helper from GNU Octave.');
    end
    folder = fileparts(mfilename('fullpath'));
    output = drd_bor_closed.resource_path(folder, 'build', ['octave-', OCTAVE_VERSION]);
    if ~exist(output, 'dir'), mkdir(output); end
    binary_file = drd_bor_closed.resource_path(output, 'drd_bor_mom_closed_oct.oct');
    original_path = getenv('PATH');
    setenv('PATH', [drd_bor_closed.resource_path(OCTAVE_HOME, 'bin'), pathsep, original_path]);
    cleanup = onCleanup(@() setenv('PATH', original_path)); %#ok<NASGU>
    previous_folder = pwd;
    restore = onCleanup(@() cd(previous_folder)); %#ok<NASGU>
    cd(folder);
    object_file = fullfile(output(numel(folder)+2:end), 'drd_bor_mom_closed_oct.o');
    mkoctfile('-c', '-O3', '-std=c++17', '-ffp-contract=off', ...
        'drd_bor_mom_closed_oct.cc', '-o', object_file);
    mkoctfile(object_file, '-o', binary_file(numel(folder)+2:end));
    fprintf('Built closed BoR-MoM Octave backend: %s\n', binary_file);
end
