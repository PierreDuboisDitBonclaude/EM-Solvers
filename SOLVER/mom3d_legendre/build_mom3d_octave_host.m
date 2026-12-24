function build_mom3d_octave_host()
% Optional OpenMP acceleration. No MATLAB Runtime or MATLAB compiler needed.
assert(exist('OCTAVE_VERSION','builtin')~=0,'Build this module in GNU Octave.');
root=fileparts(mfilename('fullpath'));
old=getenv('PATH');restore=onCleanup(@()setenv('PATH',old));
setenv('PATH',[fullfile(OCTAVE_HOME,'bin'),pathsep,old]);
here=pwd;cd(root);back=onCleanup(@()cd(here));
clear mom3d_host_oct
mkoctfile('-c','-O3','-fopenmp','-fno-fast-math','-ffp-contract=off',...
    fullfile('native','mom3d_host_oct.cc'),'-o','mom3d_host_oct.o');
mkoctfile('-fopenmp','mom3d_host_oct.o','-lblas','-o','mom3d_host_oct.oct');
rehash;
end
