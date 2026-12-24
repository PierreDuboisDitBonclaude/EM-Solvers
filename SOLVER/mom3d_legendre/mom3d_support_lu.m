function [apply,d]=mom3d_support_lu(A,T,P,o)
% Global sparse right inverse on a support graph. Only the preconditioner is sparsified.
n=size(A,1);nf=numel(P);loc=T.loc;count=cellfun(@(v)numel(v.id),loc);
ids=cellfun(@(v)v.id(:),loc,'UniformOutput',false);I=sparse(vertcat(ids{:}),repelem((1:nf)',count(:)),1,n,nf);
J=T.edges.id;E=sparse(repmat((1:nf)',4,1),J(:),1,nf,max(J(:)));G=spones(E*E.');
scale=sqrt(full(max(abs(A),[],2)));assert(all(isfinite(scale)&scale>0),'Empty/nonfinite near equation.');
budget=o.memory_limit_mb*2^20;work_limit=o.support_work_ratio;
if work_limit==0,work_limit=32*o.restart;end
d=struct('active',false,'attempts',{{}},'factor_nnz',0,'estimated_factor_bytes',0,'work_limit',work_limit);
for layer=o.support_neighbor_layers:-1:0
    if layer==0,H=speye(nf);else,H=G;end
    trip=count*H*count.';if 48*trip>.3*budget
        d.attempts{end+1}=struct('layer',layer,'status','support_graph_budget');continue;
    end
    Z=A.*spones((I*H)*I.');S=spones(Z);ord=symamd(S);ord=ord(:);
    c=double(symbfact(S(ord,ord),'sym'));pred=2*sum(c);work=sum(c.^2);clear S
    % Symbolic count excludes numerical pivots: leave headroom for fronts, factors and work.
    bytes=72*pred+48*nnz(Z)+80*n;ratio=work/max(1,nnz(A));
    a=struct('layer',layer,'input_nnz',nnz(Z),'symbolic_lu_nnz',pred,'estimated_bytes',bytes,'work_ratio',ratio,'status','selected');
    if bytes>.52*budget||ratio>work_limit
        a.status='symbolic_budget';d.attempts{end+1}=a;clear Z;continue;
    end
    h=1./scale(ord);D=spdiags(h,0,n,n);Z=D*Z(ord,ord)*D;clear D
    % Four-output sparse LU keeps numerical row and column permutations explicit.
    [L,U,pr,pc]=lu(Z,'vector');clear Z
    pivot=abs(diag(U));if any(~isfinite(pivot))||any(pivot<=eps)
        a.status='unstable_pivot';d.attempts{end+1}=a;clear L U;continue;
    end
    nz=nnz(L)+nnz(U);d.attempts{end+1}=a;d.active=true;d.layer=layer;d.factor_nnz=nz;
    d.estimated_factor_bytes=24*nz+64*n;d.minimum_scaled_pivot=min(pivot);
    input=ord(pr);output=ord(pc);apply=@(v)apply_lu(v,L,U,input,output,scale);return;
end
[apply,alt]=mom3d_patch_ras(A,T,P,o);d.fallback='complete_patch_schwarz';d.schwarz=alt;
d.factor_nnz=alt.factor_nnz;d.estimated_factor_bytes=alt.estimated_factor_bytes;
end
function y=apply_lu(v,L,U,i,j,scale)
y=complex(zeros(size(v)));y(j,:)=(U\(L\(v(i,:)./scale(i))))./scale(j);
end
