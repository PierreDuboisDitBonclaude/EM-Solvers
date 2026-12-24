function build_mlfmm3d_native(only)
if nargin==0,only='all';end
root=fileparts(mfilename('fullpath'));kinds={'group','cache','wave'};if ispc,kinds{end+1}='wave_gpu';end;for kind=kinds
stem=kind{1};if ~strcmp(only,'all')&&~strcmp(only,stem),continue;end
src=fullfile(root,'native',[stem '_mex.cpp']);bin=['mlfmm3d_' stem '_mex'];
if exist('OCTAVE_VERSION','builtin')
    old=getenv('PATH');restore=onCleanup(@()setenv('PATH',old));setenv('PATH',[fullfile(OCTAVE_HOME,'bin'),pathsep,old]);
    here=pwd;cd(root);back=onCleanup(@()cd(here));
    mkoctfile('--mex','-c','-O3','-fopenmp','-fno-fast-math','-ffp-contract=off',src,'-o',[stem '_bridge.o']);
    mkoctfile('--mex','-fopenmp',[stem '_bridge.o'],'-o',bin);clear back restore;
else
    cfg=mex.getCompilerConfigurations('C++','Selected');
    if ~isempty(cfg)&&contains(lower(cfg.Name),'microsoft'),flags={'COMPFLAGS=$COMPFLAGS /openmp /fp:precise'};
    else,flags={'CXXFLAGS=$CXXFLAGS -fopenmp -ffp-contract=off','LDFLAGS=$LDFLAGS -fopenmp'};end
    mex('-R2017b','-O',flags{:},'-output',bin,'-outdir',root,src);
end
end
rehash;
end
