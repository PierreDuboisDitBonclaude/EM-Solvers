function [apply,d]=mom3d_patch_spai(A,T,o)
% Grouped right sparse approximate inverse. Each original unknown owns one RHS column.
n=size(A,1);nf=numel(T.loc);own=zeros(n,1);ids=cell(nf,1);
for e=1:nf,ii=T.loc{e}.id(:);own(ii(own(ii)==0))=e;ids{e}=ii;end
assert(all(own>0));[~,perm]=sort(own);off=[0;cumsum(accumarray(own,1,[nf 1]))];
edge=T.edges.id;E=sparse(repmat((1:nf)',4,1),edge(:),1,nf,max(edge(:)));adj=spones(E*E.');
scale=1./sqrt(full(max(abs(A),[],2)));assert(all(isfinite(scale))&&all(scale>0));
budget=o.memory_limit_mb*2^20;I=cell(nf,1);J=I;val=I;nz=0;fallback=0;small=0;max_rows=0;max_cols=0;
batch=1;batched=0;systems={};
if nf>=128&&exist('OCTAVE_VERSION','builtin')&&ispc&&~isreal(A)&&issparse(A)&& ...
        isfield(o,'backend')&&ismember(o.backend,{'native_cpu','cuda'})&&o.native_threads~=1&& ...
        ismember(o.precision,{'fp64_compat','fp64_scaled'})&&exist('mom3d_host_oct','file')==3&&exist('mom3d_green_mex','file')==3
    % One BLAS thread per independent OpenMP support; restore even on error.
    fn=@mom3d_green_mex;prev=fn('blas_threads',0);
    if prev>0
        guard=onCleanup(@()restore_threads(fn,prev));
        old=fn('blas_threads',1);
        workers=o.native_threads;if ~workers,workers=min(prev,32);end
        batch=min(64,workers*4);
    end
end
for e=1:nf
    j=1+mod(e-1,batch);
    if j==1
        count=min(batch,nf-e+1);supports=cell(count,1);groups=supports;systems={};
        for i=1:count
            h=e+i-1;groups{i}=perm(off(h)+1:off(h+1));
            candidates=h;if o.support_neighbor_layers,candidates=find(adj(:,h));end
            supports{i}=unique(vertcat(ids{candidates}));
            if ~isempty(groups{i})&&numel(supports{i})>numel(ids{h})+o.schwarz_halo_dofs
                supports{i}=ids{h};small=small+1;
            end
        end
        if batch>1,systems=mom3d_host_oct('gram',A,scale,supports,groups,workers,.06*budget);end
    end
    group=groups{j};if isempty(group),continue;end
    s=supports{j};nc=numel(s);ready=~isempty(systems)&&~isempty(systems{j,1});
    if ready,nr=systems{j,3};else,a=A(:,s);rows=find(any(a,2));nr=numel(rows);end
    if 80*(nz+numel(group)*nc)+80*nc*(nc+nr)>.40*budget
        s=ids{e};a=A(:,s);rows=find(any(a,2));nr=numel(rows);nc=numel(s);small=small+1;ready=false;
    end
    assert(80*(nz+numel(group)*nc)+80*nc*(nc+nr)<=.40*budget,'Sparse inverse exceeds RAM budget even on a single patch.');
    if ready
        G=systems{j,1};rhs=systems{j,2};batched=batched+1;
    else
        [hit,idx]=ismember(group,rows);assert(all(hit));C=(full(a(rows,:)).*scale(rows)).*scale(s).';
        G=C'*C;rhs=C(idx,:)';
    end
    [R,flag]=chol((G+G')/2);
    if ~flag&&rcond(R)>sqrt(sqrt(eps))
        value=R\(R'\rhs);
    else
        % Avoid normal equations on poorly resolved local current spaces.
        if ready
            a=A(:,s);rows=find(any(a,2));[hit,idx]=ismember(group,rows);assert(all(hit));
            C=(full(a(rows,:)).*scale(rows)).*scale(s).';
        end
        [U,S,V]=svd(C,'econ');sv=diag(S);ok=sv>sqrt(eps)*max(sv);value=V(:,ok)*(U(idx,ok)'./sv(ok));fallback=fallback+1;
    end
    value=(scale(s).*value).*scale(group).';ir=s(:,ones(1,numel(group)));jc=group(:,ones(1,numel(s))).';
    I{e}=ir(:);J{e}=jc(:);val{e}=value(:);nz=nz+numel(value);max_rows=max(max_rows,nr);max_cols=max(max_cols,nc);
end
M=sparse(vertcat(I{:}),vertcat(J{:}),vertcat(val{:}),n,n);assert(all(isfinite(nonzeros(M))));
[apply,parallel]=mom3d_sparse_apply(M,o);d=struct('groups',sum(diff(off)>0),'matrix_nnz',nnz(M),'factor_nnz',nnz(M),'estimated_factor_bytes',24*nnz(M)+8*(n+1), ...
    'layer_limit',o.support_neighbor_layers,'limited_to_own_patch',small,'svd_fallbacks',fallback,'max_equations',max_rows,'max_support',max_cols);
d.parallel_spmv=parallel;
d.parallel_gram_groups=batched;
end
function restore_threads(fn,count)
old=fn('blas_threads',count);
end
