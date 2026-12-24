function build_legendre_native()
root=fileparts(mfilename('fullpath'));src=fullfile(root,'native','ring_mex.cpp');
if exist('OCTAVE_VERSION','builtin')
 old=getenv('PATH');restore=onCleanup(@()setenv('PATH',old)); %#ok<NASGU>
 setenv('PATH',[fullfile(OCTAVE_HOME,'bin'),pathsep,old]);
 mkoctfile('--mex','-O3','-fopenmp','-fno-fast-math','-ffp-contract=off',src,'-o',fullfile(root,'legendre_ring_mex'));
else
 cfg=mex.getCompilerConfigurations('C++','Selected');
 if ~isempty(cfg)&&contains(lower(cfg.Name),'microsoft')
   flags={'COMPFLAGS=$COMPFLAGS /openmp /fp:precise'};
 else,flags={'CXXFLAGS=$CXXFLAGS -fopenmp -ffp-contract=off','LDFLAGS=$LDFLAGS -fopenmp'};end
 mex('-R2017b','-O',flags{:},'-outdir',root,'-output','legendre_ring_mex',src);
end
rehash;
end
