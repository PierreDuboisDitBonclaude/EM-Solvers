function build_gaussian_qd()
%BUILD_GAUSSIAN_QD Build the active shared selected-precision backend.
root=fileparts(fileparts(mfilename('fullpath')));

drd_boc_closed_gaussian.backends.native_cpu.build_gaussian_precision();
end
