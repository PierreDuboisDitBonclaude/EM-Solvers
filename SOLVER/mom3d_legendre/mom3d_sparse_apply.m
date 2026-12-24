function [apply,accelerated]=mom3d_sparse_apply(A,o)
% Store a nonconjugating transpose only when its extra workspace fits.
accelerated=exist('OCTAVE_VERSION','builtin')~=0 && issparse(A) && ~isreal(A) && ...
    isfield(o,'backend') && any(strcmp(o.backend,{'native_cpu','cuda'})) && ...
    any(strcmp(o.precision,{'fp64_compat','fp64_scaled'})) && o.native_threads~=1 && ...
    nnz(A)>=100000 && 32*(size(A,1)+size(A,2))<=.08*o.memory_limit_mb*2^20 && ...
    exist('mom3d_host_oct','file')==3;
if accelerated
    if 24*nnz(A)+32*(size(A,1)+size(A,2))<=.08*o.memory_limit_mb*2^20
        At=A.';
    elseif size(A,1)==size(A,2) && mom3d_host_oct('symmetric',A)
        At=A;
    else
        accelerated=false;
    end
end
if accelerated
    nt=o.native_threads;
    apply=@(x)mom3d_host_oct('spmv',At,full(x),nt);
else
    apply=@(x)A*x;
end
end
