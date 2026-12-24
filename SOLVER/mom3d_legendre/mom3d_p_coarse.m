function [apply,d]=mom3d_p_coarse(A,xyz,T,o)
% Balanced two-level Schwarz: the order-one trace is a nested physical current space.
n=size(A,1);[fine,d]=mom3d_ras(A,xyz,o);mask=false(n,1);
for e=1:numel(T.loc)
    z=T.loc{e};if isempty(z.spec),continue;end
    j=z.spec(:,2)<2 & z.spec(:,3)==0;mask(z.id(j))=true;
end
ic=find(mask);nc=numel(ic);d.coarse_dofs=nc;d.coarse_active=false;
% Worst-case dense storage for the small LU and its work, plus both rectangular sparse blocks.
if nc==0,apply=fine;d.coarse_reason='empty_trace';return;end
if 96*double(nc)^2+d.estimated_factor_bytes>.5*o.memory_limit_mb*2^20
    apply=fine;d.coarse_reason='budget';return;
end
cols=A(:,ic);if 48*nnz(cols)+96*double(nc)^2+d.estimated_factor_bytes>.5*o.memory_limit_mb*2^20
    apply=fine;d.coarse_reason='budget';return;
end
rows=A(ic,:);[L,U,pr,pc]=lu(cols(ic,:),'vector');
assert(all(isfinite(nonzeros(U)))&&all(diag(U)~=0),'Singular coarse trace factor.');
back=zeros(nc,1);back(pc)=1:nc;
apply=@(v)balanced(v,fine,rows,cols,ic,L,U,pr,back);
d.coarse_active=true;d.coarse_reason='full_order_one_trace';d.coarse_factor_nnz=nnz(L)+nnz(U);
end
function y=balanced(v,fine,rows,cols,ic,L,U,pr,back)
r=v(ic,:);tmp=U\(L\r(pr,:));c=tmp(back,:);y=fine(v-cols*c);
r=rows*y;tmp=U\(L\r(pr,:));y(ic,:)=y(ic,:)+c-tmp(back,:);
end
