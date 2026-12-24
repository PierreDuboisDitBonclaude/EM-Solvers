function [x,flag,count,trace]=mom3d_krylov(A,b,Q,k,o,pre,notify,check)
% Restarted GMRES. Report the unscaled, explicitly recomputed residual.
n=numel(b);m=min(n,o.restart);sc=ones(n,1);
if nargin<8,check=[];end
if strcmp(o.precision,'fp64_scaled')
    d=sum(abs(Q.B{4}).^2,1)/k^2;
    for j=1:3,d=d+sum(abs(Q.B{j}).^2,1);end
    sc=1./sqrt(max(full(d(:)),realmin));
end
if isempty(pre),to_current=@(z)sc.*z;else,to_current=@(z)pre(z./sc);end
B=@(z)sc.*A(to_current(z));rhs=sc.*b;bn=norm(b);rn=max(norm(rhs),realmin);
z=zeros(n,1);x=z;count=0;flag=1;trace=struct('iteration',[],'projected_scaled',[],'true_unscaled',[]);
if bn==0,flag=0;return;end
for it=1:o.max_iterations
    if it==1,r=rhs;else,r=rhs-B(z);end % z starts at zero; all operator and preconditioner maps are linear.
    beta=norm(r);if beta==0,flag=0;break;end
    V=complex(zeros(n,m+1));V(:,1)=r/beta;
    R=complex(zeros(m,m));cs=zeros(m,1);sn=complex(cs);g=complex(zeros(m+1,1));g(1)=beta;
    for j=1:m
        w=B(V(:,j));h=V(:,1:j)'*w;w=w-V(:,1:j)*h;
        a=V(:,1:j)'*w;w=w-V(:,1:j)*a;h=h+a;
        hnext=norm(w);breakdown=hnext<=eps*norm(h);if ~breakdown,V(:,j+1)=w/hnext;end
        % Apply previous complex Givens rotations; update the small QR in O(j).
        w=[h;hnext];for t=1:j-1,old=w(t);w(t)=cs(t)*old+sn(t)*w(t+1);w(t+1)=-conj(sn(t))*old+cs(t)*w(t+1);end
        aa=w(j);bb=w(j+1);hyp=hypot(abs(aa),abs(bb));
        if hyp==0,cs(j)=1;sn(j)=0;elseif aa==0,cs(j)=0;sn(j)=conj(bb)/abs(bb);else,cs(j)=abs(aa)/hyp;sn(j)=(aa/abs(aa))*conj(bb)/hyp;end
        R(1:j-1,j)=w(1:j-1);R(j,j)=cs(j)*aa+sn(j)*bb;g(j+1)=-conj(sn(j))*g(j);g(j)=cs(j)*g(j);count=count+1;
        projected=abs(g(j+1))/rn;trace.iteration(end+1,1)=count;trace.projected_scaled(end+1,1)=projected;trace.true_unscaled(end+1,1)=NaN;
        if o.progress_interval>0&&(count==1||mod(count,o.progress_interval)==0)
            notify(sprintf('GMRES %d | projected scaled residual %.3g',count,projected));
        end
        checkpoint=~isempty(check)&&any(count==check.iterations);
        if j==m||breakdown||projected<=o.linear_tolerance||checkpoint
            if any(strcmp(o.precision,{'double_double','quad_double','mpfr'}))
                y=mom3d_linsolve(R(1:j,1:j),g(1:j),o);
            else,y=R(1:j,1:j)\g(1:j);end
            candidate=z+V(:,1:j)*y;x=to_current(candidate);
            actual=norm(A(x)-b)/max(bn,realmin);trace.true_unscaled(end)=actual;
            if o.progress_interval>0,notify(sprintf('GMRES %d | verified unscaled residual %.3g',count,actual));end
            if checkpoint&&check.visit(count,x,actual,trace)&&actual>o.linear_tolerance,return;end
            if actual<=o.linear_tolerance,flag=0;return;end
            if j==m||breakdown,z=candidate;break;end
        end
    end
end
end
