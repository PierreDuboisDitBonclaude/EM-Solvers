function build_axial_contour()
% Local Windows CPU backend, using the existing Green MPFR runtime.
assert(ispc,'Use the portable M-file reference on other platforms.');
here=fileparts(mfilename('fullpath'));
mp=fullfile(here,'+drd_green','+backends','+native_cpu','+mpfr');
inc={['-I' mp],['-I' fullfile(mp,'include')]};
src=fullfile(here,'green_contour_mex.cpp');
if exist('OCTAVE_VERSION','builtin')
    old=getenv('PATH');clean=onCleanup(@()setenv('PATH',old));
    setenv('PATH',[fullfile(OCTAVE_HOME,'bin') pathsep old]);
    cwd=pwd;restore=onCleanup(@()cd(cwd));cd(here);
    % mkoctfile can pass unquoted temporary object names to the linker.
    tmp=getenv('TMPDIR');reset=onCleanup(@()setenv('TMPDIR',tmp));setenv('TMPDIR','.');
    mp=fullfile('+drd_green','+backends','+native_cpu','+mpfr');
    mkoctfile('--mex','-O3','-fopenmp','-std=c++17','-ffp-contract=off', ...
        ['-I' mp],['-I' fullfile(mp,'include')],'green_contour_mex.cpp');
else
    cc=mex.getCompilerConfigurations('C++','Selected');
    if ~isempty(cc)&&contains(cc.Manufacturer,'Microsoft')
        flags={'COMPFLAGS=$COMPFLAGS /O2 /openmp /fp:strict /std:c++17'};
    else
        flags={'CXXFLAGS=$CXXFLAGS -O3 -std=c++17 -fopenmp -ffp-contract=off','LDFLAGS=$LDFLAGS -fopenmp'};
    end
    mex('-R2017b',flags{:},inc{:},src,'-outdir',here,'-output','green_contour_mex');
end
end
