function build_field_combine_mpfr()
%BUILD_FIELD_COMBINE_MPFR Build the active solver-local transport kernel.
root=fileparts(fileparts(mfilename('fullpath')));

clear build_direct_transport
drd_combine.backends.native_cpu.build_direct_transport();
end
