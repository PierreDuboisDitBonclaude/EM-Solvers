function build_gaussian_fp64_scaled()
%BUILD_GAUSSIAN_FP64_SCALED Build the active shared selected-precision backend.
root=fileparts(fileparts(mfilename('fullpath')));

drd_boc_closed_gaussian.backends.native_cpu.build_gaussian_precision();
end
