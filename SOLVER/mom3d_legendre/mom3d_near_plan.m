function s=mom3d_near_plan(P,T,orders,k,o,native)
% One assembly only: never share coefficients, excitations, or Green blocks across solves.
n=numel(P);ne=numel(T.edges.count);s=struct('self',zeros(n,1),'edge',zeros(ne,1),'jobs',zeros(0,5));
s.stats=struct('self_requests',n,'edge_requests',0,'self_reuses',0,'edge_reuses',0, ...
    'quadrature_pairs_saved',0,'stored_bytes',0,'prepared_blocks',0,'execution','reference');
budget=min(.08*o.memory_limit_mb,o.interaction_cache_mb)*2^20;
if strcmp(o.near_assembly,'reference')||~ismember(o.precision,{'fp64_compat','fp64_scaled'})||128*(n+ne)>budget,return;end
% The actual shared edges, including each side's orientation. Two patches
% sharing more than one edge use the reference code's nonsingular-pair branch.
ed=T.edges;two=find(ed.count(:)==2);[~,ix]=sort(ed.id(:));
ends=cumsum(ed.count(:));first=ends(two)-1;
[a,e]=ind2sub([n 4],ix(first));[b,f]=ind2sub([n 4],ix(first+1));
swap=a>b;tmp=a(swap);a(swap)=b(swap);b(swap)=tmp;tmp=e(swap);e(swap)=f(swap);f(swap)=tmp;
if ~isempty(a)
    [~,~,ic]=unique([a b],'rows');multiplicity=accumarray(ic,1);
    keep=a~=b & multiplicity(ic)==1 & (orders.duffy(a)|orders.duffy(b));
    a=a(keep);b=b(keep);e=e(keep);f=f(keep);two=two(keep);
end
a=a(:);b=b(:);e=e(:);f=f(:);two=two(:);m=numel(two);
selfq=orders.self(:);eq=reshape(max(orders.near(a),orders.near(b)),[],1);
jobs=[(1:n).' (1:n).' zeros(n,2) selfq;a b e f eq];rep=(1:n+m).';
s.stats.edge_requests=m;
% Only translate well-conditioned, affine quadrangles. Curved, warped or
% electrically non-equivalent elements retain distinct blocks. Hash bins
% propose a match; the unrounded geometry is checked before accepting it.
lin=find(cellfun(@(p)p.g==1,P(:)));origin=zeros(n,3);shape=zeros(n,12);tol=zeros(n,1);names=cell(numel(lin),1);
for j=1:numel(lin)
    i=lin(j);p=P{i}.ctrl;origin(i,:)=p(1,:);d=p-p(1,:);shape(i,:)=reshape(d.',1,[]);
    sv=svd(d([2 3],:));unit=min(sv(2),1/k);at=eps(max(abs(p(:))));
    tol(i)=min(8*at,1024*eps*unit);
    if sv(2)<=1e-8*sv(1)||at>1024*eps*unit||max(abs(d(4,:)-d(2,:)-d(3,:)))>tol(i),tol(i)=0;end
    names{j}=sprintf('%d,',[T.loc{i}.spec T.loc{i}.sign(:)].');
end
[~,~,basis]=unique(names);ok=tol(lin)>0;sel=lin(ok);bid=zeros(n,1);bid(lin)=basis;
if ~isempty(sel)
    h=32*max(tol(sel));g=(1:n).';g(sel)=sel(group(shape(sel,:),bid(sel),tol(sel),h));
    [~,u,ic]=unique([g(sel) selfq(sel)],'rows','first');rep(sel)=sel(u(ic));
    edgeSel=find(tol(a)>0 & tol(b)>0);
    if ~isempty(edgeSel)
        i=a(edgeSel);j=b(edgeSel);side=e(edgeSel);other=f(edgeSel);
        flip=ed.reverse(sub2ind([n 4],i,side))~=ed.reverse(sub2ind([n 4],j,other));
        % Verify both shapes and their separation against the same candidate.
        vals=[shape(i,:) shape(j,:) origin(j,:)-origin(i,:)];
        key=[g(i) g(j) side other flip eq(edgeSel)];
        v=group(vals,key,min(tol(i),tol(j)),h);
        rep(n+edgeSel)=n+edgeSel(v);
    end
end
cnt=accumarray(rep,1,[n+m 1]);ids=find(cnt>1|(native&cnt>0));
dofs=cellfun(@(l)numel(l.id),T.loc(:));sizes=16*dofs(jobs(ids,1)).*dofs(jobs(ids,2))+256;
% Prefer reused blocks if not all native results fit. The unchanged M-code
% remains available for every block outside the configured memory budget.
[~,ord]=sort(cnt(ids),'descend');ids=ids(ord);sizes=sizes(ord);
use=cumsum(sizes)<=budget-128*(n+ne);ids=ids(use);sizes=sizes(use);
num=zeros(n+m,1);num(ids)=1:numel(ids);s.jobs=jobs(ids,:);s.self=num(rep(1:n));s.edge(two)=num(rep(n+1:end));
s.stats.self_reuses=sum(cnt(ids(ids<=n))-1);s.stats.edge_reuses=sum(cnt(ids(ids>n))-1);
cost=(4+2*(ids>n)).*jobs(ids,5).^4;
s.stats.quadrature_pairs_saved=sum((cnt(ids)-1).*cost);s.stats.stored_bytes=sum(sizes);s.stats.prepared_blocks=numel(ids);
end

function r=group(v,meta,tol,h)
[~,first,ic]=unique([meta round(v/h)],'rows','first');r=first(ic);
bad=max(abs(v-v(r,:)),[],2)>min(tol,tol(r));r(bad)=find(bad);
end
