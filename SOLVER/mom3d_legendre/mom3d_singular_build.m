function mom3d_singular_build
% Build only the local singular MEX. The optional CUDA DLL uses the separate CMD in native/.
root=fileparts(mfilename('fullpath'));src=fullfile('native','mom3d_singular_mex.cpp');
here=pwd;cd(root);back=onCleanup(@()cd(here)); %#ok<NASGU>
if exist('OCTAVE_VERSION','builtin')
    old=getenv('PATH');restore=onCleanup(@()setenv('PATH',old)); %#ok<NASGU>
    setenv('PATH',[fullfile(OCTAVE_HOME,'bin'),pathsep,old]);
    % mkoctfile 10 on Windows leaves its generated ABI object's temp path unquoted.
    vars={'TMPDIR','TMP','TEMP'};values=cellfun(@getenv,vars,'UniformOutput',false);
    if ispc
        temp_restore=onCleanup(@()restore_env(vars,values)); %#ok<NASGU>
        for i=1:numel(vars),setenv(vars{i},'.');end
    end
    obj=fullfile('native','mom3d_singular_oct.o');
    mkoctfile('--mex','-c','-O3','-fopenmp','-fno-fast-math','-ffp-contract=off',src,'-o',obj);
    mkoctfile('--mex','-fopenmp',obj,'-o','mom3d_singular_mex');
else
    c=mex.getCompilerConfigurations('C++','Selected');
    if ~isempty(c)&&contains(lower(c.Name),'microsoft'),flags={'COMPFLAGS=$COMPFLAGS /openmp /fp:precise'};
    else,flags={'CXXFLAGS=$CXXFLAGS -fopenmp -ffp-contract=off','LDFLAGS=$LDFLAGS -fopenmp'};end
    mex('-R2017b','-O',flags{:},'-output','mom3d_singular_mex','-outdir',root,src);
end
rehash;
end
function restore_env(vars,values)
for i=1:numel(vars),setenv(vars{i},values{i});end
end
