function [apply,d]=mom3d_ras(A,xyz,o)
% Right preconditioner only: disjoint geometric cores with overlapping local solves.
n=size(A,1);assert(issparse(A)&&isequal(size(A),[n n])&&isequal(size(xyz),[n 3]));
strength=strcmp(o.preconditioner,'near_schwarz_strength');retained=[];sweeps=1;
if strength
    scale=sqrt(full(max(abs(A),[],2)));assert(all(isfinite(scale)&scale>0),'Empty/nonfinite near equation.');
    sweeps=o.schwarz_sweeps;
end
core=o.schwarz_core_dofs;halo=o.schwarz_halo_dofs;todo={(1:n).'};cores={};
while ~isempty(todo)
    ix=todo{end};todo(end)=[];
    if numel(ix)<=core,cores{end+1}=ix;continue;end %#ok<AGROW>
    [~,dim]=max(max(xyz(ix,:),[],1)-min(xyz(ix,:),[],1));
    [~,j]=sortrows([xyz(ix,dim),ix],[1 2]);ix=ix(j);h=floor(numel(ix)/2);
    todo(end+1:end+2)={ix(h+1:end),ix(1:h)};
end
parts=cell(size(cores));used=0;limit=.3*o.memory_limit_mb*2^20;
links=0;max_size=0;stored=0;
for k=1:numel(cores)
    ix=cores{k};nc=numel(ix);neighbours=[];
    if halo>0
        neighbours=find(any(A(:,ix),2));neighbours=setdiff(neighbours,ix);
        if strength && ~isempty(neighbours)
            % Compare normalized off-core coupling energy, not distance across empty space.
            V=abs(A(neighbours,ix)).^2;score=(V*(1./scale(ix).^2))./scale(neighbours).^2;
            [~,j]=sortrows([-score,neighbours],[1 2]);energy=cumsum(score(j));total=energy(end);
            need=find(energy>=o.schwarz_halo_energy*total,1);take=min(halo,need);neighbours=neighbours(j(1:take));
            retained(end+1)=energy(take)/max(realmin,total); %#ok<AGROW>
        elseif numel(neighbours)>halo
            % Prefer adjacent equations physically closest to the bounding box of the core.
            lo=min(xyz(ix,:),[],1);hi=max(xyz(ix,:),[],1);x=xyz(neighbours,:);
            dist=sum(max(max(lo-x,0),x-hi).^2,2);
            mid=sum((x-(lo+hi)/2).^2,2);[~,j]=sortrows([dist,mid,neighbours],[1 2 3]);
            neighbours=neighbours(j(1:halo));
        end
    end
    ids=[ix;neighbours(:)];nr=numel(ids);max_size=max(max_size,nr);
    % Reserve a dense upper bound for this local factorization in addition to retained factors.
    assert(used+80*double(nr)^2<=limit,'Local Schwarz factors exceed the configured budget; reduce the core/halo sizes.');
    [L,U,pr,pc]=lu(A(ids,ids),'vector');assert(all(isfinite(nonzeros(U)))&&all(diag(U)~=0),'Singular local Schwarz factor.');
    back=zeros(nr,1);back(pc)=1:nr;
    parts{k}=struct('core',ix,'input',ids(pr(:)),'take',back(1:nc),'L',L,'U',U);
    nz=nnz(L)+nnz(U);stored=stored+nz;links=links+nr;used=used+24*nz+8*(3*nr+2*nc+2);
end
if sweeps==1,apply=@(v)apply_parts(parts,n,v);else,apply=@(v)fixed_sweeps(A,parts,n,v,sweeps);end
d=struct('blocks',numel(parts),'max_local_dofs',max_size,'local_dofs_including_overlap',links, ...
    'factor_nnz',stored,'estimated_factor_bytes',used,'core_dofs',core,'halo_dofs_max',halo);
if strength,d.halo_rule='normalized_coupling_energy';d.retained_halo_energy=retained;d.fixed_sweeps=sweeps;end
end
function y=fixed_sweeps(A,parts,n,v,sweeps)
% A fixed number of residual corrections is linear, as required by ordinary GMRES.
y=apply_parts(parts,n,v);for j=2:sweeps,y=y+apply_parts(parts,n,v-A*y);end
end
function y=apply_parts(parts,n,v)
assert(size(v,1)==n);y=complex(zeros(size(v)));
for k=1:numel(parts)
    q=parts{k};t=q.U\(q.L\v(q.input,:));y(q.core,:)=t(q.take,:);
end
end
