function build_bor_closed_mpfr()
%BUILD_BOR_CLOSED_MPFR Build dynamically loaded MPFR modal linear solver.
root=fileparts(mfilename('fullpath'));vendor=drd_boc_closed.resource_path(fileparts(root),'vendor');
includes={strcat('-I',root),strcat('-I',drd_boc_closed.resource_path(root,'..','double_double')),strcat('-I',drd_boc_closed.resource_path(vendor,'MPFR','include')),strcat('-I',drd_boc_closed.resource_path(vendor,'QD','include'))};
if exist('OCTAVE_VERSION','builtin')~=0,output=drd_boc_closed.resource_path(root,'bin','octave');if ~exist(output,'dir'),mkdir(output);end
 old_path=getenv('PATH');cleanup=onCleanup(@()setenv('PATH',old_path)); %#ok<NASGU>
 setenv('PATH',[drd_boc_closed.native('call', 'backends/native_cpu/mpfr/build_bor_closed_mpfr.m', '__octave_config_info__','bindir') pathsep old_path]);
 mkoctfile('--mex','-O3','-fopenmp',includes{:},drd_boc_closed.resource_path(root,'bor_closed_mpfr_mex.cpp'),'-o',drd_boc_closed.resource_path(output,'bor_closed_mpfr_oct.mex'));
else,output=drd_boc_closed.resource_path(root,'bin','matlab');if ~exist(output,'dir'),mkdir(output);end
 mex('-R2017b','COMPFLAGS=$COMPFLAGS /O2 /openmp /fp:strict',includes{:},drd_boc_closed.resource_path(root,'bor_closed_mpfr_mex.cpp'),'-outdir',output,'-output','bor_closed_mpfr_mex');end
end
