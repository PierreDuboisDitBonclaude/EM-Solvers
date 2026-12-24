function build_local_geometry()
% Build in-package; no CUDA device or path changes needed at runtime.
root=fileparts(mfilename('fullpath'));
src=fullfile(root,'local_geometry.cpp');
if exist('OCTAVE_VERSION','builtin')
    prior=getenv('PATH'); restore=onCleanup(@()setenv('PATH',prior));
    setenv('PATH',[feval('__octave_config_info__','bindir') pathsep prior]);
    previous=pwd; restore=onCleanup(@()cd(previous)); cd(root);
    mkoctfile('--mex','-O3','-fopenmp','-fno-fast-math','-ffp-contract=off','local_geometry.cpp','-o','local_geometry_mex.mex');
else
    mex('-R2017b','COMPFLAGS=$COMPFLAGS /O2 /openmp /fp:strict',src,'-outdir',root,'-output','local_geometry_mex');
end
end
