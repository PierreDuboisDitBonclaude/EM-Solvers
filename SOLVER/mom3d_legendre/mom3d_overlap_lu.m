function [left,info]=mom3d_overlap_lu(A,T,P,o)
% Partition-of-unity additive Schwarz on overlapping, complete patch supports.
n=size(A,1);nf=numel(P);assert(issparse(A)&&size(A,2)==n&&numel(T.loc)==nf);
ids=cell(nf,1);xyz=zeros(nf,3);owner=zeros(n,1);
for e=1:nf
    j=T.loc{e}.id(:);ids{e}=j;owner(j(owner(j)==0))=e;xyz(e,:)=mean(P{e}.ctrl,1);
end
assert(all(owner>0));count=accumarray(owner,1,[nf 1]);
edge=T.edges.id;inc=sparse(repmat((1:nf)',size(edge,2),1),edge(:),1,nf,max(edge(:)));
adj=spones(inc*inc.');todo={find(count>0)};blocks={};
while ~isempty(todo)
    m=todo{end};todo(end)=[];
    if sum(count(m))<=o.schwarz_core_dofs||numel(m)==1,blocks{end+1}=m;continue;end %#ok<AGROW>
    [~,a]=max(max(xyz(m,:),[],1)-min(xyz(m,:),[],1));[~,j]=sortrows([xyz(m,a),m],[1 2]);m=m(j);
    [~,h]=min(abs(cumsum(count(m(1:end-1)))-sum(count(m))/2));todo(end+1:end+2)={m(h+1:end),m(1:h)};
end
idx=cell(size(blocks));cover=zeros(n,1);used=0;limit=.32*o.memory_limit_mb*2^20;
for j=1:numel(blocks)
    m=blocks{j};loc=unique(vertcat(ids{m}));cap=max(numel(loc),sum(count(m))+o.schwarz_halo_dofs);
    nei=setdiff(find(any(adj(:,m),2)),m);
    if ~isempty(nei)
        lo=min(xyz(m,:),[],1);hi=max(xyz(m,:),[],1);dist=sum(max(max(lo-xyz(nei,:),xyz(nei,:)-hi),0).^2,2);
        [~,ord]=sortrows([dist,nei],[1 2]);
        for e=reshape(nei(ord),1,[]),cand=union(loc,ids{e});if numel(cand)<=cap,loc=cand;end;end
    end
    idx{j}=loc;cover(loc)=cover(loc)+1;
end
assert(all(cover>0));nn=0;
for j=1:numel(idx)
    g=idx{j};assert(used+80*double(numel(g))^2<limit,'MoM3D:Memory','Overlapping LU exceeds the local-factor budget.');
    [L,U,pr,pc]=lu(A(g,g),'vector');assert(all(isfinite(nonzeros(U)))&&all(diag(U)~=0),'Singular overlapping LU.');
    nz=nnz(L)+nnz(U);nn=nn+nz;used=used+24*nz+40*numel(g);assert(used<limit,'MoM3D:Memory','Overlapping LU factors exceed budget.');
    blocks{j}=struct('L',L,'U',U,'i',g(pr(:)),'j',g(pc(:)));
end
weight=1./cover;left=@(v)solve(v,blocks,weight);
info=struct('blocks',numel(blocks),'factor_nnz',nn,'estimated_factor_bytes',used,'max_overlap',max(cover),'mean_overlap',mean(cover));
end
function y=solve(v,blocks,weight)
y=complex(zeros(size(v)));for j=1:numel(blocks),s=blocks{j};y(s.j,:)=y(s.j,:)+s.U\(s.L\v(s.i,:));end
y=weight.*y;
end
