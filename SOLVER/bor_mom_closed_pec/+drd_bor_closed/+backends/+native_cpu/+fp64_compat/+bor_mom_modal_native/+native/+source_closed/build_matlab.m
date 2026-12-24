function binary_file = build_matlab()
%BUILD_MATLAB Build the closed-PEC modal BoR-MoM MEX backend.
    if exist('OCTAVE_VERSION', 'builtin') ~= 0
        error('Run this helper from MATLAB.');
    end
    folder = fileparts(mfilename('fullpath'));
    output = drd_bor_closed.resource_path(folder, 'build', 'matlab');
    if ~exist(output, 'dir'), mkdir(output); end
    source = drd_bor_closed.resource_path(folder, 'drd_bor_mom_closed_mex.cpp');
    if ispc
        mex('-R2018a', '-O', 'COMPFLAGS=$COMPFLAGS /O2 /fp:precise', ...
            '-outdir', output, '-output', 'drd_bor_mom_closed_mex', source);
    else
        mex('-R2018a', '-O', ...
            'CXXFLAGS=$CXXFLAGS -O3 -std=c++17 -ffp-contract=off', ...
            '-outdir', output, '-output', 'drd_bor_mom_closed_mex', source);
    end
    binary_file = drd_bor_closed.resource_path(output, ['drd_bor_mom_closed_mex.', mexext]);
    fprintf('Built closed BoR-MoM MATLAB backend: %s\n', binary_file);
end
