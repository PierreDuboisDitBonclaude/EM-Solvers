function build_rotational_bessel()
here=fileparts(mfilename('fullpath'));
vendor=fullfile(fileparts(here),'farfield_from_currents','+drd_farfield');
include={['-I' fullfile(vendor,'+core')],['-I' fullfile(vendor,'+backends','+native_cpu','vendor','MPFR','include')]};
src=fullfile(here,'bessel_rings.cpp');
if exist('OCTAVE_VERSION','builtin')
    old=getenv('PATH');clean=onCleanup(@()setenv('PATH',old));
    setenv('PATH',[fullfile(OCTAVE_HOME,'bin') pathsep old]);
    cwd=pwd;restore=onCleanup(@()cd(cwd));cd(here);
    tmp=getenv('TMPDIR');reset=onCleanup(@()setenv('TMPDIR',tmp));setenv('TMPDIR','.');
    vendor=fullfile('..','farfield_from_currents','+drd_farfield');
    mkoctfile('--mex','-O3','-fopenmp','-std=c++17','-fno-fast-math', ...
        ['-I' fullfile(vendor,'+core')],['-I' fullfile(vendor,'+backends','+native_cpu','vendor','MPFR','include')], ...
        'bessel_rings.cpp','-o','bessel_rings_mex');
else
    cc=mex.getCompilerConfigurations('C++','Selected');
    if ~isempty(cc)&&~isempty(strfind(cc.Manufacturer,'Microsoft'))
        flags={'COMPFLAGS=$COMPFLAGS /O2 /openmp /fp:strict /std:c++17'};
    else
        flags={'CXXFLAGS=$CXXFLAGS -O3 -std=c++17 -fopenmp -fno-fast-math','LDFLAGS=$LDFLAGS -fopenmp'};
    end
    mex('-R2017b',flags{:},include{:},src,'-outdir',here,'-output','bessel_rings_mex');
end
end
