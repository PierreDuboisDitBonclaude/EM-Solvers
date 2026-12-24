function build_direct_transport()
%BUILD_DIRECT_TRANSPORT Solver-local scaled/DD/QD/MPFR OpenMP build.
base=fileparts(mfilename('fullpath'));
solver=fileparts(fileparts(base)); name='field_combine';
vendor=drd_combine.resource_path(base,'vendor','QD'); mpfr=drd_combine.resource_path(base,'vendor','MPFR','include');
source=drd_combine.resource_path(base,'direct_transport_mex.cpp');
parts={'dd_real.cpp','dd_const.cpp','qd_real.cpp','qd_const.cpp','fpu.cpp','bits.cpp','util.cpp'};
sources=cellfun(@(x)drd_combine.resource_path(vendor,'src',x),parts,'UniformOutput',false);
includes={['-I' vendor],['-I' drd_combine.resource_path(vendor,'include')],['-I' mpfr]};
if exist('OCTAVE_VERSION','builtin')
    out=drd_combine.resource_path(base,'bin','octave'); if ~exist(out,'dir'),mkdir(out);end
    mkoctfile('--mex','-O3','-std=c++17','-fopenmp','-fno-fast-math',includes{:}, ...
        source,sources{:},'-o',drd_combine.resource_path(out,[name '_transport_mex']));
else
    out=drd_combine.resource_path(base,'bin','matlab'); if ~exist(out,'dir'),mkdir(out);end
    compiler=mex.getCompilerConfigurations('C++','Selected');
    if ~isempty(compiler)&&~isempty(strfind(compiler.Manufacturer,'Microsoft'))
        flags={'COMPFLAGS=$COMPFLAGS /O2 /openmp /fp:strict'};
    else
        flags={'CXXFLAGS=$CXXFLAGS -O3 -std=c++17 -fopenmp -fno-fast-math', ...
            'LDFLAGS=$LDFLAGS -fopenmp'};
    end
    mex('-R2017b',flags{:},includes{:},source,sources{:},'-outdir',out,'-output',[name '_transport_mex']);
end
end
