function [x,comp]=mom3d_linsolve(A,b,o)
% As with the BOR backend, extended precision applies to the linear solve.
comp=[];
switch o.precision
 case 'fp64_compat',x=A\b;
 case 'fp64_scaled',s=sqrt(max(abs(A),[],2));assert(all(s>0));x=((A./s./s.')\(b./s))./s;
 otherwise
    root=fileparts(fileparts(mfilename('fullpath')));addpath(fullfile(root,'bor_mom_open_cluster'));
    if strcmp(o.precision,'mpfr'),[x,comp]=drd_boc_open.backends.native_cpu.mpfr.bor_open_mpfr_native(A,b,o.precision,o);
    else,[x,comp]=drd_boc_open.backends.native_cpu.quad_double.bor_open_qd_native(A,b,o.precision,o);end
end
end
