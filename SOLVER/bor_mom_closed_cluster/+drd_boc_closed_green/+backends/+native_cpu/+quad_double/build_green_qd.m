function build_green_qd()
%BUILD_GREEN_QD Build the active shared selected-precision backend.
root=fileparts(fileparts(mfilename('fullpath')));

drd_boc_closed_green.backends.native_cpu.quad_double.build_green_modal_qd();
end
