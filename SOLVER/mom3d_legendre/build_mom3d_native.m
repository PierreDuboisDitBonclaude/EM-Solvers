function build_mom3d_native
root=fileparts(mfilename('fullpath'));src=fullfile(root,'native','green_mex.cpp');
if exist('OCTAVE_VERSION','builtin')
    old=getenv('PATH');restore=onCleanup(@()setenv('PATH',old)); %#ok<NASGU>
    setenv('PATH',[fullfile(OCTAVE_HOME,'bin'),pathsep,old]);
    here=pwd;cd(root);back=onCleanup(@()cd(here)); %#ok<NASGU>
    mkoctfile('--mex','-c','-O3','-fopenmp','-fno-fast-math','-ffp-contract=off',fullfile('native','green_mex.cpp'),'-o','green_bridge.o');
    mkoctfile('--mex','-fopenmp','green_bridge.o','-o','mom3d_green_mex');
    build_mom3d_octave_host();
else
    cfg=mex.getCompilerConfigurations('C++','Selected');
    if ~isempty(cfg)&&contains(lower(cfg.Name),'microsoft'),flags={'COMPFLAGS=$COMPFLAGS /openmp /fp:precise'};
    else,flags={'CXXFLAGS=$CXXFLAGS -fopenmp -ffp-contract=off','LDFLAGS=$LDFLAGS -fopenmp'};end
    mex('-R2017b','-O',flags{:},'-output','mom3d_green_mex','-outdir',root,src);
end
rehash;
end
