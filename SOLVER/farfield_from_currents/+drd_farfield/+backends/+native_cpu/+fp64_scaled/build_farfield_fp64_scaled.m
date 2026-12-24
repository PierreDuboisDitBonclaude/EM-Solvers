function build_farfield_fp64_scaled()
%BUILD_FARFIELD_FP64_SCALED Build the active solver-local transport kernel.
root=fileparts(fileparts(mfilename('fullpath')));

clear build_direct_transport
drd_farfield.backends.native_cpu.build_direct_transport();
end
