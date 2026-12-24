function [backend,n,bits] = direct_transport_backend(options,solver)
%DIRECT_TRANSPORT_BACKEND Strict precision and execution selection.
p=options.precision; bits=53;
switch p
    case 'fp64_scaled', n=1;
    case 'double_double', n=2; bits=106;
    case 'quad_double', n=4; bits=212;
    case 'mpfr'
        bits=256; if isfield(options,'precision_bits'), bits=options.precision_bits; end
        assert(isnumeric(bits) && isscalar(bits) && isfinite(bits) && bits>=53 && bits==fix(bits), ...
            [solver ':PrecisionBits'],'precision_bits must be an integer >=53.');
        n=ceil(bits/53);
    otherwise, error([solver ':PrecisionUnavailable'],'Unknown precision %s.',p);
end
b='mcode_serial'; if strcmp(p,'mpfr'), b='native_cpu'; end
if isfield(options,'backend'), b=lower(strtrim(char(options.backend))); end
if any(strcmp(b,{'mcode_serial','serial_mcode','mcode','serial'}))
    backend='mcode_serial';
elseif any(strcmp(b,{'native_cpu','native_cpu_serial','native_cpu_parallel','openmp'}))
    backend='native_cpu_openmp';
elseif any(strcmp(b,{'cuda','cuda_fp64','cuda_mixed'}))
    backend='cuda';
else
    error([solver ':BackendUnavailable'],'Unknown backend %s.',b);
end
if strcmp(p,'mpfr') && ~strcmp(backend,'native_cpu_openmp')
    error([solver ':BackendUnavailable'],'MPFR is available only on native CPU.');
end
if isfield(options,'backend_function') && ~isempty(options.backend_function)
    error([solver ':BackendUnavailable'],'Custom backends must explicitly implement the precision transport contract.');
end
end
