function build_axial_cuda(recompile)
% Build the CUDA libraries once, then the MEX adapters in each interpreter.
if nargin==0,recompile=true;end
assert(ispc,'This build uses the Windows CUDA toolchain.');
here=fileparts(mfilename('fullpath'));
cwd=pwd;restore=onCleanup(@()cd(cwd));cd(here);
if recompile
    [rc,msg]=system('build_axial_cuda.bat 2>&1');
    assert(rc==0,'Axial:Build','CUDA build failed. Check CUDA_PATH and Visual Studio. %s',msg);
end
if exist('OCTAVE_VERSION','builtin')
    old=getenv('PATH');clean=onCleanup(@()setenv('PATH',old));
    setenv('PATH',[fullfile(OCTAVE_HOME,'bin') pathsep old]);
    tmp=getenv('TMPDIR');reset=onCleanup(@()setenv('TMPDIR',tmp));setenv('TMPDIR','.');
end
for j=1:2
    if j==1
        folder='green_surface_transfer';name='green_contour_cuda_mex';flags={'-DAXIAL_GREEN'};
    else
        folder='farfield_rotational_bessel';name='bessel_cuda_mex';flags={};
    end
    dest=fullfile('..','..',folder);
    if exist('OCTAVE_VERSION','builtin')
        mkoctfile('--mex','-O3',flags{:},'axial_cuda_mex.cpp','-o',fullfile(dest,name));
    else
        mex('-R2017b','-O',flags{:},'axial_cuda_mex.cpp','-outdir',dest,'-output',name);
    end
end
end
