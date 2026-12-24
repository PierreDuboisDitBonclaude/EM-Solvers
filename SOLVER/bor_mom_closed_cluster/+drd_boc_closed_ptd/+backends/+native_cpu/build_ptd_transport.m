function report=build_ptd_transport()
%BUILD_PTD_TRANSPORT Build all native PTD precisions using solver-local sources.
root=fileparts(mfilename('fullpath'));
vendor=drd_boc_closed_ptd.resource_path(root,'vendor','QD');
names={'dd_real.cpp','dd_const.cpp','qd_real.cpp','qd_const.cpp','fpu.cpp','bits.cpp','util.cpp'};
src=cellfun(@(n)drd_boc_closed_ptd.resource_path(vendor,'src',n),names,'UniformOutput',false);
inc={['-I' root],['-I' vendor],['-I' drd_boc_closed_ptd.resource_path(vendor,'include')], ...
    ['-I' drd_boc_closed_ptd.resource_path(root,'vendor','MPFR','include')]};
if exist('OCTAVE_VERSION','builtin')~=0
    env='octave';out=drd_boc_closed_ptd.resource_path(root,'bin',env);if ~exist(out,'dir'),mkdir(out);end
    old=getenv('PATH');clean=onCleanup(@()setenv('PATH',old));
    setenv('PATH',[mkoctfile('-p','BINDIR'),pathsep,old]);
    mkoctfile('--mex','-O3','-fopenmp','-ffp-contract=off',inc{:}, ...
        drd_boc_closed_ptd.resource_path(root,'ptd_transport_native_mex.cpp'),src{:}, ...
        '-o',drd_boc_closed_ptd.resource_path(out,'ptd_transport_native_mex.mex'));
else
    env='matlab';out=drd_boc_closed_ptd.resource_path(root,'bin',env);if ~exist(out,'dir'),mkdir(out);end
    mex('-R2017b','COMPFLAGS=$COMPFLAGS /O2 /openmp /fp:strict',inc{:}, ...
        drd_boc_closed_ptd.resource_path(root,'ptd_transport_native_mex.cpp'),src{:}, ...
        '-outdir',out,'-output','ptd_transport_native_mex');
end
report=struct('environment',env,'output',out,'self_contained_sources',true);
end
