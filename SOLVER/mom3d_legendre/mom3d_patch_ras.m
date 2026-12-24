function [apply,d]=mom3d_patch_ras(A,T,P,o)
% Partition complete patches. Never sever an element's Legendre expansion to fill a halo.
n=size(A,1);nf=numel(P);owners=zeros(n,1);cen=zeros(nf,3);ids=cell(nf,1);
for e=1:nf
    j=T.loc{e}.id(:);owners(j(owners(j)==0))=e;ids{e}=j;cen(e,:)=mean(P{e}.ctrl,1);
end
assert(all(owners>0)&&all(isfinite(cen(:))));w=accumarray(owners,1,[nf 1]);
labels=cell(nf,1);[~,s]=sort(owners);ends=[0;cumsum(w)];for e=1:nf,labels{e}=s(ends(e)+1:ends(e+1));end
edge=T.edges.id;con=sparse(repmat((1:nf)',4,1),edge(:),1,nf,max(edge(:)));adj=spones(con*con.');
todo={find(w>0)};cores={};
while ~isempty(todo)
    m=todo{end};todo(end)=[];
    if sum(w(m))<=o.schwarz_core_dofs||numel(m)==1,cores{end+1}=m;continue;end %#ok<AGROW>
    [~,a]=max(max(cen(m,:),[],1)-min(cen(m,:),[],1));[~,j]=sortrows([cen(m,a),m],[1 2]);m=m(j);
    [~,h]=min(abs(cumsum(w(m(1:end-1)))-sum(w(m))/2));todo(end+1:end+2)={m(h+1:end),m(1:h)};
end
used=0;limit=.4*o.memory_limit_mb*2^20;blocks=cell(size(cores));count=0;max_size=0;links=0;
mult=o.schwarz_sweeps>1;layers=o.schwarz_sweeps-1;
for k=1:numel(cores)
    m=cores{k};core=vertcat(labels{m});local=unique(vertcat(ids{m}));
    neigh=find(any(adj(:,m),2));neigh=setdiff(neigh,m);cap=numel(core)+o.schwarz_halo_dofs;
    if ~isempty(neigh)
        lo=min(cen(m,:),[],1);hi=max(cen(m,:),[],1);dist=sum(max(max(lo-cen(neigh,:),0),cen(neigh,:)-hi).^2,2);
        [~,j]=sortrows([dist,neigh],[1 2]);for e=reshape(neigh(j),1,[])
            enlarged=union(local,ids{e});if numel(enlarged)<=cap,local=enlarged;end
        end
    end
    nr=numel(local);assert(used+80*double(nr)^2<limit,'Patch Schwarz budget exceeded.');
    [L,U,pr,pc]=lu(A(local,local),'vector');assert(all(diag(U)~=0)&&all(isfinite(nonzeros(U))),'Singular patch Schwarz factor.');
    [~,ii]=ismember(core,local);back=zeros(nr,1);back(pc)=1:nr;nz=nnz(L)+nnz(U);count=count+nz;
    q=struct('L',L,'U',U,'input',local(pr(:)),'take',back(ii),'core',core,'touch',[],'link',[]);
    if mult
        sub=A(:,core);q.touch=find(any(sub,2));q.link=sub(q.touch,:);used=used+24*nnz(q.link)+8*(numel(q.touch)+numel(core)+1);
    end
    used=used+24*nz+8*(3*nr+2*numel(core)+2);assert(used<limit,'Patch Schwarz factors/links exceed the RAM budget.');
    blocks{k}=q;max_size=max(max_size,nr);links=links+nr;
end
apply=@(v)act(blocks,n,v,mult,layers);
d=struct('blocks',numel(blocks),'estimated_factor_bytes',used,'factor_nnz',count,'max_local_dofs',max_size, ...
    'local_dofs_including_overlap',links,'order_one_trace_preserved',true,'sweeps',o.schwarz_sweeps);
end
function y=act(blocks,n,v,mult,layers)
y=complex(zeros(size(v)));assert(size(y,1)==n);r=v;order=1:numel(blocks);
if layers==2,order=[order fliplr(order)];end
for j=order
    q=blocks{j};t=q.U\(q.L\r(q.input,:));z=t(q.take,:);y(q.core,:)=y(q.core,:)+z;
    if mult,r(q.touch,:)=r(q.touch,:)-q.link*z;end
end
end
