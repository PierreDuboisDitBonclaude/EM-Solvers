function build_farfield_mpfr()
%BUILD_FARFIELD_MPFR Build the active solver-local transport kernel.
root=fileparts(fileparts(mfilename('fullpath')));

clear build_direct_transport
drd_farfield.backends.native_cpu.build_direct_transport();
end
