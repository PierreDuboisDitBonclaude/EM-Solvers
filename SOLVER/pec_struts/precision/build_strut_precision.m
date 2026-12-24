function build_strut_precision()
folder=fileparts(mfilename('fullpath'));src=fullfile(folder,'strut_hankel.cpp');
home=fullfile(getenv('ProgramFiles'),'GNU Octave','Octave-10.3.0','mingw64');bin=fullfile(home,'bin');
if ispc,old=getenv('PATH');cl=onCleanup(@()setenv('PATH',old));setenv('PATH',[bin pathsep old]);end %#ok<NASGU>
if exist('OCTAVE_VERSION','builtin')
    out=fullfile(folder,'octave');if ~exist(out,'dir'),mkdir(out);end
    if ispc
        inc=fullfile(home,'include',['octave-' version],'octave');lib=fullfile(home,'lib','octave',version);
        assert(strcmp(version,'10.3.0'),'Use mkoctfile for a different Octave MEX ABI.');
        cmd=sprintf('"%s" -shared -O2 -DSTRUT_OCTAVE_MEX_ABI=1 -Wl,--export-all-symbols -I"%s" "%s" -L"%s" -loctmex -loctinterp -lmpfr -lgmp -o "%s"', ...
            fullfile(bin,'g++.exe'),inc,src,lib,fullfile(out,'strut_hankel.mex'));[rc,msg]=system(cmd);assert(rc==0,'%s',msg);
    else,mkoctfile('--mex','-O2',src,'-lmpfr','-lgmp','-o',fullfile(out,'strut_hankel'));end
else
    out=fullfile(folder,'matlab');if ~exist(out,'dir'),mkdir(out);end
    if ispc
        cmd=sprintf('"%s" -shared -O2 -DMATLAB_MEX_FILE -Wl,--export-all-symbols -I"%s" "%s" "%s" "%s" -L"%s" -l:libmex.dll -l:libmx.dll -o "%s"', ...
        fullfile(bin,'g++.exe'),fullfile(matlabroot,'extern','include'),src,fullfile(home,'lib','libmpfr.dll.a'),fullfile(home,'lib','libgmp.dll.a'), ...
        fullfile(matlabroot,'bin','win64'),fullfile(out,['strut_hankel.' mexext]));[rc,msg]=system(cmd);assert(rc==0,'%s',msg);
    else,mex('-R2017b',src,'-lmpfr','-lgmp','-outdir',out);end
end
end
