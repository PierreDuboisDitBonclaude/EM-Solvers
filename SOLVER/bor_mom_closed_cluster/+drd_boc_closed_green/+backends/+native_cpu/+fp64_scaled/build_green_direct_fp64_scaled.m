function build_green_direct_fp64_scaled()
%BUILD_GREEN_DIRECT_FP64_SCALED Build the active shared selected-precision backend.
root=fileparts(fileparts(mfilename('fullpath')));

drd_boc_closed_green.backends.native_cpu.quad_double.build_green_modal_qd();
end
