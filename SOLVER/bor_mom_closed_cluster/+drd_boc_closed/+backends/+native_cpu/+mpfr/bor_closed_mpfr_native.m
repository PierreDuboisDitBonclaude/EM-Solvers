function [coefficients, components, residual, detail] = ...
        bor_closed_mpfr_native(matrix, rhs, precision, options)
%BOR_CLOSED_MPFR_NATIVE Native OpenMP arbitrary-precision modal solve.
bits=option(options,'precision_bits',256);root=fileparts(mfilename('fullpath'));
if ~isnumeric(bits)||~isscalar(bits)||~isfinite(bits)||bits<53||bits~=fix(bits)
 error('bor_mom_closed_pec:PrecisionBits','precision_bits must be an integer >= 53.');
end
runtime=drd_boc_closed.resource_path(root,'runtime','windows-x64-threadsafe');
if exist(runtime,'dir')~=7,error('bor_mom_closed_pec:MPFRRuntimeMissing','The solver-local MPFR runtime is missing.');end
if exist('OCTAVE_VERSION','builtin')~=0,name='bor_closed_mpfr_oct';
else,name='bor_closed_mpfr_mex';end
if drd_boc_closed.native('exists', 'backends/native_cpu/mpfr/bor_closed_mpfr_native.m', name,'file')==0,error('bor_mom_closed_pec:MPFRBackendMissing','Build with build_bor_closed_mpfr.');end
started=tic;[coefficients,residual,thread_safe,threads_used]=drd_boc_closed.native('call', 'backends/native_cpu/mpfr/bor_closed_mpfr_native.m', name,complex(double(matrix)),complex(double(rhs)),double(bits),runtime);
components=[];detail=struct('backend','native_cpu_openmp','precision',precision,'precision_bits',bits,'elapsed_seconds',toc(started),'parallel_execution',threads_used>1,'threads_used',threads_used,'mpfr_thread_safe',logical(thread_safe),'matrix_assembly_precision','fp64','linear_solve_precision','mpfr');
end
function value=option(input,name,fallback),value=fallback;if isfield(input,name)&&~isempty(input.(name)),value=input.(name);end,end
