function build_green_modal_qd()
if exist('OCTAVE_VERSION','builtin') ~= 0
    setenv('PATH',[drd_green.native('call', 'backends/native_cpu/quad_double/build_green_modal_qd.m', '__octave_config_info__','bindir'),pathsep,getenv('PATH')]);
end
%BUILD_GREEN_MODAL_QD Build the solver-local DD/QD modal physics core.
root = fileparts(mfilename('fullpath'));
vendor = drd_green.resource_path(fileparts(root), 'vendor', 'QD');
names = {'dd_real', 'dd_const', 'qd_real', 'qd_const', 'fpu', 'bits', 'util'};
sources = cellfun(@(name) drd_green.resource_path(vendor, 'src', [name '.cpp']), ...
    names, 'UniformOutput', false);
include = {['-I' vendor], ['-I' drd_green.resource_path(vendor, 'include')]};
if exist('OCTAVE_VERSION', 'builtin') ~= 0
    output = drd_green.resource_path(root, 'bin', 'octave');
    if ~exist(output, 'dir'), mkdir(output); end
    previous=pwd; restore=onCleanup(@()cd(previous)); cd(root);
    vendor=fullfile('..','vendor','QD');
    include={['-I' vendor],['-I' fullfile(vendor,'include')]};
    sources=cellfun(@(n)fullfile(vendor,'src',[n '.cpp']),names,'UniformOutput',false);
    output=fullfile('+bin','+octave');
    mkoctfile('--mex', '-O3', '-fopenmp', '-fno-fast-math', '-ffp-contract=off', include{:}, ...
        'green_modal_qd_mex.cpp', sources{:}, ...
        '-o', fullfile(output, 'green_modal_qd_indexed_oct.mex'));
else
    output = drd_green.resource_path(root, 'bin', 'matlab');
    if ~exist(output, 'dir'), mkdir(output); end
    mex('-R2017b', 'COMPFLAGS=$COMPFLAGS /O2 /openmp /fp:strict', include{:}, ...
        drd_green.resource_path(root, 'green_modal_qd_mex.cpp'), sources{:}, ...
        '-outdir', output, '-output', 'green_modal_qd_indexed_mex');
end
end
