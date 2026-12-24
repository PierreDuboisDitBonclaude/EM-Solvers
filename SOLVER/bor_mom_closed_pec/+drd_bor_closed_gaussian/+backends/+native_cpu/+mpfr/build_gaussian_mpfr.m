function build_gaussian_mpfr()
%BUILD_GAUSSIAN_MPFR Build the active shared selected-precision backend.
root=fileparts(fileparts(mfilename('fullpath')));

drd_bor_closed_gaussian.backends.native_cpu.build_gaussian_precision();
end
