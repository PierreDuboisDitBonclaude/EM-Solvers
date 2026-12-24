function build_bor_closed_qd()
%BUILD_BOR_CLOSED_QD Build statically linked DD/QD modal linear solver.
root=fileparts(mfilename('fullpath'));
vendor=drd_bor_closed.resource_path(fileparts(root),'vendor','QD');
sources={drd_bor_closed.resource_path(vendor,'src','dd_real.cpp'),drd_bor_closed.resource_path(vendor,'src','dd_const.cpp'), ...
 drd_bor_closed.resource_path(vendor,'src','qd_real.cpp'),drd_bor_closed.resource_path(vendor,'src','qd_const.cpp'), ...
 drd_bor_closed.resource_path(vendor,'src','fpu.cpp'),drd_bor_closed.resource_path(vendor,'src','bits.cpp'),drd_bor_closed.resource_path(vendor,'src','util.cpp')};
includes={strcat('-I',root),strcat('-I',vendor),strcat('-I',drd_bor_closed.resource_path(vendor,'include'))};
if exist('OCTAVE_VERSION','builtin')~=0
 old_path=getenv('PATH');cleanup=onCleanup(@()setenv('PATH',old_path)); %#ok<NASGU>
 setenv('PATH',[drd_bor_closed.native('call', 'backends/native_cpu/double_double/build_bor_closed_qd.m', '__octave_config_info__','bindir') pathsep old_path]);
 output=drd_bor_closed.resource_path(root,'bin','octave');if ~exist(output,'dir'),mkdir(output);end
 mkoctfile('--mex','-O3','-fopenmp','-ffp-contract=off','-fno-fast-math',includes{:},drd_bor_closed.resource_path(root,'bor_closed_qd_mex.cpp'),sources{:},'-o',drd_bor_closed.resource_path(output,'bor_closed_qd_oct.mex'));
else
 output=drd_bor_closed.resource_path(root,'bin','matlab');if ~exist(output,'dir'),mkdir(output);end
 mex('-R2017b','COMPFLAGS=$COMPFLAGS /O2 /openmp /fp:strict',includes{:},drd_bor_closed.resource_path(root,'bor_closed_qd_mex.cpp'),sources{:},'-outdir',output,'-output','bor_closed_qd_mex');
end
end
