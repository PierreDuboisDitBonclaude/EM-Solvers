function [x,d]=mom3d_flexible_near(Z,b,A,P,L,opt,audit,notify)
% Weighted flexible GMRES. V=L*Vraw; the right near solve still receives a
% physical residual, not an already inverse-scaled vector. Save Z*W to test
% the ordinary (unweighted) residual without an additional far application.
n=numel(b);bn=norm(b);x=complex(zeros(n,1));raw=b;steps=0;
d=struct('steps',0,'passed',false,'relative',[],'weighted',[],'checked',[],'inner_steps',[], ...
 'right_s',[],'left_s',[],'product_s',[],'iteration_s',[],'audit_s',[],'elapsed',0);
if bn==0,d.passed=true;d.checked=0;return;end
weight_inner=isfield(opt,'weight_inner')&&opt.weight_inner;
msgscale=1;if isfield(opt,'reference_scale'),msgscale=opt.reference_scale;end
audit_label='checked';if isfield(opt,'audit_label'),audit_label=opt.audit_label;end
maxit=opt.max_steps;m=min([opt.restart,maxit,n]);assert(80*double(n)*(m+1)<.45*opt.memory_limit_mb*2^20,'FGMRES exceeds vector budget.');
t0=tic;lb=max(norm(L(b)),realmin);
if opt.inner_steps>0
    if isfield(opt,'solve_options'),[mul,d.parallel_spmv]=mom3d_sparse_apply(A,opt.solve_options);
    else,mul=@(v)A*v;d.parallel_spmv=false;end
end
while steps<maxit
    v=L(raw);beta=norm(v);assert(beta>0&&isfinite(beta),'Degenerate left-preconditioned residual.');
    V=complex(zeros(n,m+1));Vraw=V;W=V(:,1:m);ZW=W;H=complex(zeros(m+1,m));V(:,1)=v/beta;Vraw(:,1)=raw/beta;
    base=x;rhs=zeros(m+1,1);rhs(1)=beta;
    for j=1:min(m,maxit-steps)
        tick=tic;t=tic;
        if opt.inner_steps>0
            if weight_inner
                [q,~,~,~,rv]=gmres(@(u)L(mul(P(u))),V(:,j),min(n,opt.inner_steps),opt.inner_tol,1);
            else
                [q,~,~,~,rv]=gmres(@(u)mul(P(u)),Vraw(:,j),min(n,opt.inner_steps),opt.inner_tol,1);
            end
            W(:,j)=P(q);inner=numel(rv)-1;
        else,W(:,j)=P(Vraw(:,j));inner=0;end
        right=toc(t);t=tic;ZW(:,j)=Z(W(:,j));product=toc(t);
        t=tic;w=L(ZW(:,j));left=toc(t);h=V(:,1:j)'*w;w=w-V(:,1:j)*h;delta=V(:,1:j)'*w;w=w-V(:,1:j)*delta;
        h=h+delta;hn=norm(w);H(1:j,j)=h;H(j+1,j)=hn;
        stop=hn<=eps*max(norm(h),realmin);if ~stop,V(:,j+1)=w/hn;Vraw(:,j+1)=(ZW(:,j)-Vraw(:,1:j)*h)/hn;end
        if isfield(opt,'solve_options')&&ismember(opt.solve_options.precision,{'double_double','quad_double','mpfr'})
            [q0,r0]=qr(H(1:j+1,1:j),0);y=mom3d_linsolve(r0,q0'*rhs(1:j+1),opt.solve_options);
        else,y=H(1:j+1,1:j)\rhs(1:j+1);end
        r=raw-ZW(:,1:j)*y;rr=norm(r)/bn;
        steps=steps+1;d.relative(steps)=rr;d.weighted(steps)=norm(rhs(1:j+1)-H(1:j+1,1:j)*y)/lb;
        d.inner_steps(steps)=inner;d.right_s(steps)=right;d.left_s(steps)=left;d.product_s(steps)=product;d.iteration_s(steps)=toc(tick);
        check=any(steps==opt.checkpoints)||rr<=opt.tolerance||steps==maxit||stop;
        d.checked(steps)=NaN;d.audit_s(steps)=0;
        if check
            candidate=base+W(:,1:j)*y;t=tic;d.checked(steps)=norm(b-audit(candidate))/bn;d.audit_s(steps)=toc(t);
            d.passed=d.checked(steps)<=opt.tolerance&&rr<=opt.tolerance;
            notify(sprintf('Outer %d: %s %.8g, unweighted operator %.8g, product %.3fs, whole step %.3fs.',steps,audit_label,msgscale*d.checked(steps),msgscale*rr,product,d.iteration_s(steps)));
        end
        if d.passed||stop||steps>=maxit||j==m
            x=base+W(:,1:j)*y;if ~d.passed&&~stop&&steps<maxit
                raw=b-Z(x);assert(norm(raw-r)/bn<1e-8,'FGMRES residual drift.');
            end;break;
        end
    end
    if d.passed||stop,break;end
end
d.steps=steps;d.elapsed=toc(t0);
end
