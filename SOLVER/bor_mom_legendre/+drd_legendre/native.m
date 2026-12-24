function [K,C,S]=native(d,r,m,sk,n,v,w,o)
persistent cache key;
if ~isequal(key,[n m])
 t=reshape((pi/n)*(v+(0:n-1)),[],1);wt=repmat(w,n,1)/(2*n);
 cache=[sin(t/2),wt.*cos(m*t),wt.*cos(m*t).*cos(t),wt.*sin(m*t).*sin(t)];key=[n m];
end
if isempty(which('legendre_ring_mex')),error('LegendreBOR:NativeMissing','Build the ring kernel in this runtime with build_legendre_native.');end
lib='';if strcmp(o.backend,'cuda')
 lib=fullfile(fileparts(fileparts(mfilename('fullpath'))),'legendre_ring_cuda.dll');
 assert(exist(lib,'file')==2,'Missing CUDA DLL. Run native/build_cuda.cmd first.');
end
F=legendre_ring_mex(d,r,[m sk pi/n o.native_threads],cache,[v,w],lib);
K=complex(F(:,1),F(:,2));C=complex(F(:,3),F(:,4));S=complex(F(:,5),F(:,6));
end
