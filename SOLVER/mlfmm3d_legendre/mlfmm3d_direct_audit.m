function f=mlfmm3d_direct_audit(x,v,k,sig,o)
% One physical-point group coupled to itself: every ordered pair, no expansion or octree.
n=size(x,1);cols=size(v,2);assert(n>0&&n<intmax('int32')/4&&size(v,1)==n&&cols>0);
g=zeros(n,1,'int32');off=int32([0;n]);ptr=int32([0;1]);adj=int32(0);dll='';
if strcmp(o.backend,'cuda'),dll=fullfile(fileparts(mfilename('fullpath')),'mlfmm3d_cuda.dll');end
f=complex(zeros(size(v)));for j=1:4:cols
    c=j:min(cols,j+3);f(:,c)=mlfmm3d_group_mex(x,g,off,ptr,adj,v(:,c),k,sig,o.native_threads,o.gpu_limit_mb,dll);
end
end
