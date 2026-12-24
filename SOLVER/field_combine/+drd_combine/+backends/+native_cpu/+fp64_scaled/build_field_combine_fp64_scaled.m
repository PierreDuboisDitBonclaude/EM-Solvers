function build_field_combine_fp64_scaled()
%BUILD_FIELD_COMBINE_FP64_SCALED Build the active solver-local transport kernel.
root=fileparts(fileparts(mfilename('fullpath')));

clear build_direct_transport
drd_combine.backends.native_cpu.build_direct_transport();
end
