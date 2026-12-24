function em_build_octave()
% Optional local FP64 OpenMP build for em_example. No installer or downloads.
assert(exist('OCTAVE_VERSION','builtin')~=0,'This helper is for Octave only.');
base=fullfile(fileparts(mfilename('fullpath')),'SOLVER');
old=pwd; cleanup=onCleanup(@()cd(old));
oldpath=getenv('PATH'); envclean=onCleanup(@()setenv('PATH',oldpath));
setenv('PATH',[fullfile(OCTAVE_HOME,'bin'),pathsep,oldpath]);
% Octave's Windows linker does not quote its temporary object paths.
if ispc
    temp=getenv('TEMP'); tmp=getenv('TMP'); tmpdir=getenv('TMPDIR');
    a=onCleanup(@()setenv('TEMP',temp));
    b=onCleanup(@()setenv('TMP',tmp));
    c=onCleanup(@()setenv('TMPDIR',tmpdir));
    setenv('TEMP','.'); setenv('TMP','.'); setenv('TMPDIR','.');
end
flags={'--mex','-O3','-fopenmp','-fno-fast-math','-ffp-contract=off'};
cd(fullfile(base,'gaussian_source','+drd_gaussian','+backends','+native_cpu','+fp64_compat'));
out=fullfile('+bin','+octave');
if ~isfolder(out),mkdir(out);end
mkoctfile(flags{:},'gaussian_fp64_compat_mex.cpp','-o',fullfile(out,'gaussian_fp64_compat_oct.mex'));
modules={'swe_field','+drd_swe_field';'swe_from_currents','+drd_swe_current'};
for i=1:2
    cd(fullfile(base,modules{i,1},modules{i,2},'+backends','+native_cpu','+fp64_compat','+swe_native'));
    if ~isfolder(out),mkdir(out);end
    for name={'swe_regular_radial_batch_mex','swe_current_ring_mex','swe_evaluate_points_mex'}
        mkoctfile(flags{:},'-Isrc','-DSWE_LOCK_OPENMP_RUNTIME',fullfile('src',[name{1} '.cpp']),...
            '-o',fullfile(out,[name{1} '.mex']));
    end
end
rehash;
end
