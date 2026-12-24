function build_gaussian_precision()
if exist('OCTAVE_VERSION','builtin') ~= 0
    setenv('PATH',[drd_boc_closed_gaussian.native('call', 'backends/native_cpu/build_gaussian_precision.m', '__octave_config_info__','bindir'),pathsep,getenv('PATH')]);
end
%BUILD_GAUSSIAN_PRECISION Build the solver-local scaled DD/QD/MPFR physics core.
root=fileparts(mfilename('fullpath'));
vendor=drd_boc_closed_gaussian.resource_path(root,'vendor','QD');
sources=cellfun(@(n) drd_boc_closed_gaussian.resource_path(vendor,'src',n), ...
    {'dd_real.cpp','dd_const.cpp','qd_real.cpp','qd_const.cpp','fpu.cpp','bits.cpp','util.cpp'}, ...
    'UniformOutput',false);
includes={['-I' root],['-I' vendor],['-I' drd_boc_closed_gaussian.resource_path(vendor,'include')], ...
    ['-I' drd_boc_closed_gaussian.resource_path(root,'mpfr','include')]};
if exist('OCTAVE_VERSION','builtin')
    output=drd_boc_closed_gaussian.resource_path(root,'bin','octave');
    if ~exist(output,'dir'), mkdir(output); end
    mkoctfile('--mex','-O3','-fopenmp','-fno-fast-math','-ffp-contract=off',includes{:}, ...
        drd_boc_closed_gaussian.resource_path(root,'gaussian_precision_native_mex.cpp'),sources{:}, ...
        '-o',drd_boc_closed_gaussian.resource_path(output,'gaussian_precision_native_mex.mex'));
else
    output=drd_boc_closed_gaussian.resource_path(root,'bin','matlab');
    if ~exist(output,'dir'), mkdir(output); end
    mex('-R2017b','COMPFLAGS=$COMPFLAGS /O2 /openmp /fp:strict',includes{:}, ...
        drd_boc_closed_gaussian.resource_path(root,'gaussian_precision_native_mex.cpp'),sources{:}, ...
        '-outdir',output,'-output','gaussian_precision_native_mex');
end
end
