function build_panel_arithmetic(octave_home)
% On Windows use the MPC/MPFR/GMP runtime installed with Octave, not a second solver.
if nargin==0,octave_home='C:\Program Files\GNU Octave\Octave-10.3.0\mingw64';end
folder=fileparts(mfilename('fullpath'));src=fullfile(folder,'panel_arithmetic.cpp');
if ispc
    oldpath=getenv('PATH');restore=onCleanup(@()setenv('PATH',oldpath)); %#ok<NASGU>
    bin=fullfile(octave_home,'bin');setenv('PATH',[bin pathsep oldpath]);
end
if exist('OCTAVE_VERSION','builtin')
    out=fullfile(folder,'octave');if ~exist(out,'dir'),mkdir(out);end
    mkoctfile('--mex','-O2','-std=c++17',src,'-lmpc','-lmpfr','-lgmp','-o',fullfile(out,'panel_arithmetic'));
else
    out=fullfile(folder,'matlab');if ~exist(out,'dir'),mkdir(out);end
    if ispc
        lib=fullfile(octave_home,'lib');
        cmd=sprintf('"%s" -shared -O2 -std=c++17 -DMATLAB_MEX_FILE -Wl,--export-all-symbols -I"%s" "%s" "%s" "%s" "%s" -L"%s" -l:libmex.dll -l:libmx.dll -o "%s"', ...
            fullfile(bin,'g++.exe'),fullfile(matlabroot,'extern','include'),src, ...
            fullfile(lib,'libmpc.dll.a'),fullfile(lib,'libmpfr.dll.a'),fullfile(lib,'libgmp.dll.a'), ...
            fullfile(matlabroot,'bin','win64'),fullfile(out,['panel_arithmetic.' mexext]));
        [rc,msg]=system(cmd);assert(rc==0,'%s',msg);
    else
        mex('-R2017b',src,'-lmpc','-lmpfr','-lgmp','-outdir',out,'-output','panel_arithmetic');
    end
end
end
