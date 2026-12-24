function [blocks,handled]=mom3d_singular_batch(P,T,jobs,k,sig,o)
% Raw signed local EFIE blocks; jobs = [test trial testSide trialSide order].
% Self: i==j, both sides zero. Edge: shared local sides 1..4. No base
% subtraction, global scatter, conjugation, or external EFIE prefactor.
% Empty/false means use the original M path for the entire batch.
blocks=cell(0,1);handled=false;
if ~any(strcmp(o.precision,{'fp64_compat','fp64_scaled'}))||~any(strcmp(o.backend,{'native_cpu','cuda'})),return;end
if exist('mom3d_singular_mex','file')~=3,return;end
dll='';
if strcmp(o.backend,'cuda')
    if ~ispc,return;end
    dll=fullfile(fileparts(mfilename('fullpath')),'mom3d_singular_cuda.dll');
    if exist(dll,'file')~=2,return;end
end
assert(isnumeric(jobs)&&isreal(jobs)&&~issparse(jobs)&&size(jobs,2)==5&&ismatrix(jobs),'Expected N-by-5 singular jobs.');
assert(isscalar(k)&&isreal(k)&&isfinite(k)&&k>0&&isscalar(sig)&&ismember(sig,[-1 1]),'Invalid wave parameters.');
if isempty(jobs),handled=true;return;end
jobs=double(jobs);assert(all(isfinite(jobs(:))&jobs(:)==fix(jobs(:))));
ij=jobs(:,1:2);assert(all(ij(:)>=1&ij(:)<=numel(P))&&all(jobs(:,5)>=1));
self=ij(:,1)==ij(:,2);edge=~self;
assert(all(all(jobs(self,3:4)==0))&&all(all(jobs(edge,3:4)>=1&jobs(edge,3:4)<=4)));
flip=zeros(size(self));
if any(edge)
    a=sub2ind(size(T.edges.reverse),ij(edge,1),jobs(edge,3));
    b=sub2ind(size(T.edges.reverse),ij(edge,2),jobs(edge,4));
    assert(all(T.edges.id(a)==T.edges.id(b)),'Sides do not identify a common edge.');
    flip(edge)=T.edges.reverse(a)~=T.edges.reverse(b);
end
[used,~,idx]=unique(ij(:));jobs(:,1:2)=reshape(idx,size(ij));p=P(used);loc=T.loc(used);
% Imported patch degrees can be int64. Normalize only the private batch descriptors.
for i=1:numel(p)
    if isinteger(p{i}.g),p{i}.g=double(p{i}.g);end
    if isinteger(loc{i}.p),loc{i}.p=double(loc{i}.p);end
end
if any(cellfun(@(x)x.g>12,p))||any(cellfun(@(x)x.p>13,loc)),return;end
[orders,~,r]=unique(jobs(:,5));rules=cell(numel(orders),1);
for v=1:numel(orders),rules{v}=gauss_rule(orders(v));end
args=[jobs flip r]; % Column 7 indexes the (shared) Gauss node/weight table.
[blocks,handled]=mom3d_singular_mex(p,loc,args,rules,double(k),double(sig),double(o.native_threads),dll,double(o.gpu_limit_mb));
end

function R=gauss_rule(n)
% Same Jacobi matrix, sorted eigenvalues and squared first eigenvector row as the M kernel.
persistent lastN lastR
if isequal(lastN,n),R=lastR;return;end
if n==1,R=[0 2];else
    v=(1:n-1)./sqrt(4*(1:n-1).^2-1);[V,D]=eig(diag(v,1)+diag(v,-1));
    [t,i]=sort(diag(D));R=[t,2*V(1,i).'.^2];
end
lastN=n;lastR=R;
end
