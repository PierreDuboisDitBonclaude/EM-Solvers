function out=core(op,s,target,o)
% Serial reference for the complete Fourier/Galerkin EFIE and field synthesis.
switch op
 case 'solve'
    inc=s.incident;s=rmfield(s,'incident');p=s.phys;m=o.m_values;
    sig=2*strcmp(o.time_convention,'exp(+iwt)')-1;
    s.kind='bor_mom_legendre_solution';s.options=o;s.time_convention=o.time_convention;s.sig=sig;
    s.coefficients=complex(zeros(s.ndof,numel(m)));s.precision_components=cell(size(m));
    res=zeros(size(m));cond_est=nan(size(m));s.diagnostics.angular_nodes_half=8*ceil(o.phi_count/16);
    flip=ones(s.ndof,1);flip(s.phi_dofs)=-1;
    rhs=excitation(s,inc,o);omega=2*pi*p.f;
    for ma=unique(abs(m))
        A=assemble(s,ma,o)*(sig*1i*omega*p.mu_0);
        if o.estimate_condition,cond_est(abs(m)==ma)=rcond(A);end
        for j=find(abs(m)==ma)
            b=rhs(:,j);if m(j)<0,b=flip.*b;end
            [x,components]=linsolve_mode(A,b,o);
            res(j)=norm(A*x-b)/max(norm(b),realmin);
            if m(j)<0
                x=flip.*x;
                if ~isempty(components)
                    components.real_components=flip.*components.real_components;
                    components.imag_components=flip.*components.imag_components;
                end
            end
            s.coefficients(:,j)=x;s.precision_components{j}=components;
        end
    end
    s.diagnostics.modal_relative_residual=res;s.diagnostics.extended_components_frame='physical_signed_m';
    s.diagnostics.modal_reciprocal_condition_estimate=cond_est;
    out=s;
 case 'farfield',out=far(s,target.direction_xyz,o);
 case 'currents',out=currents(s,o);
 case 'field',out=near(s,target.xyz_m,o);
 otherwise,error('LegendreBOR:Operation','Unknown operation.');
end
end

function [x,comp]=linsolve_mode(A,b,o)
comp=[];
switch o.precision
 case 'fp64_compat',x=A\b;
 case 'fp64_scaled',x=drd_boc_open_geometry.equilibrated_solve(A,b);
 case {'double_double','quad_double'}
    [x,comp]=drd_boc_open.backends.native_cpu.quad_double.bor_open_qd_native(A,b,o.precision,o);
 case 'mpfr'
    [x,comp]=drd_boc_open.backends.native_cpu.mpfr.bor_open_mpfr_native(A,b,o.precision,o);
end
end

function A=assemble(s,m,o)
ne=size(s.dofs,1);[a,b]=find(triu(true(ne)));a=a.';b=b.';
[rm,zm]=geo(s,0,1:ne);[r,z]=geo(s,[-1;1],1:ne);
len=hypot(diff(r),diff(z));dist=hypot(rm(a)-rm(b),zm(a)-zm(b));
near=dist<=o.near_distance_ratio.*max(len(a),len(b));same=a==b;
A=complex(zeros(s.ndof));p=s.basis_order;k=s.phys.k;nlocal=2*p+1;
parity=[ones(1,p+1),-ones(1,p)];
for group=1:3
 if group==1,masks=~near&~same;n=o.quadrature_order;
 elseif group==2,masks=near&~same;n=o.near_quadrature_order;
 else,masks=same;n=o.singular_quadrature_order;end
 aa=a(masks);bb=b(masks);if isempty(aa),continue;end
 [x,w]=gauss(n);[t,u]=ndgrid(x,x);W=w*w.';t=t(:);u=u(:);W=W(:);
 if group==3
   % Two ordered halves. Squaring the distance to the diagonal resolves the log singularity.
   v=(u+1)/2;W=W.*(1-t).*v;u=t+(1-t).*v.^2;
 end
 [Bt,Dt,Ct]=shape(t,p);[Bu,Du,Cu]=shape(u,p);
 step=max(1,floor(19000/numel(t)));
 for first=1:step:numel(aa)
   ix=first:min(numel(aa),first+step-1);ea=aa(ix);eb=bb(ix);
   [rt,zt,drt,dzt]=geo(s,t,ea);[ru,zu,dru,dzu]=geo(s,u,eb);
   [K,C,S]=rings(rt,zt,ru,zu,m,s.sig*k,o);
   TT=W.*(drt.*dru.*C+dzt.*dzu.*K);PP=W.*rt.*ru.*C;
   TP=-1i*W.*drt.*ru.*S;PT=1i*W.*rt.*dru.*S;D=-W.*K/k^2;
   blocks=zeros(nlocal*nlocal,numel(ix))+0i;
   for j=1:nlocal
    for i=1:nlocal
     id=i+nlocal*(j-1);
     if i<=p+1&&j<=p+1
       blocks(id,:)=(Bt(:,i).*Bu(:,j)).'*TT+(Dt(:,i).*Du(:,j)).'*D;
     elseif i<=p+1
       v=Cu(:,j-p-1);blocks(id,:)=(Bt(:,i).*v).'*TP+1i*m*(Dt(:,i).*v).'*D;
     elseif j<=p+1
       v=Ct(:,i-p-1);blocks(id,:)=(v.*Bu(:,j)).'*PT-1i*m*(v.*Du(:,j)).'*D;
     else
       v=Ct(:,i-p-1).*Cu(:,j-p-1);blocks(id,:)=v.'*(PP+m^2*D);
     end
    end
   end
   for h=1:numel(ix)
    I=s.dofs(ea(h),:);J=s.dofs(eb(h),:);L=reshape(blocks(:,h),nlocal,nlocal);
    % Reaction reciprocity: transposition reverses the signed Fourier mode.
    Lr=(parity.'*parity).*L.';
    ii=I>0;jj=J>0;
    if group==3,A(I(ii),I(ii))=A(I(ii),I(ii))+L(ii,ii)+Lr(ii,ii);
    else
      A(I(ii),J(jj))=A(I(ii),J(jj))+L(ii,jj);
      A(J(jj),I(ii))=A(J(jj),I(ii))+Lr(jj,ii);
    end
   end
 end
end
end

function [K,C,S]=rings(rt,zt,ru,zu,m,sk,o)
% Integral over relative azimuth. First subinterval has a near-axis sinh map.
sz=size(rt);d=hypot(rt(:)-ru(:),zt(:)-zu(:));r=sqrt(rt(:).*ru(:));
n=ceil(o.phi_count/16);h=pi/n;[x,w]=gauss(8);v=(x+1)/2;w=w/2;
if ~strcmp(o.backend,'mcode_serial')
 [K,C,S]=drd_legendre.native(d,r,m,sk,n,v,w,o);K=reshape(K,sz);C=reshape(C,sz);S=reshape(S,sz);return
end
theta=reshape(h*(v+(0:n-1)),1,[]);wt=repmat(w,n,1)*h/(2*pi);
T=[wt.*cos(m*theta.'),wt.*cos(m*theta.').*cos(theta.'),wt.*sin(m*theta.').*sin(theta.')];
out=complex(zeros(numel(d),3));s2=sin(theta/2);
for first=1:128:numel(d)
 ix=first:min(first+127,numel(d));dist=hypot(d(ix),2*r(ix).*s2);
 tight=d(ix)<h*r(ix)*.5;
 G=exp(-1i*sk*dist)./dist;G(tight,1:8)=0;val=G*T;
 if any(tight)
   a=d(ix(tight))./r(ix(tight));b=asinh(h./a);ph=a.*sinh(b*v.');
   R=hypot(d(ix(tight)),2*r(ix(tight)).*sin(ph/2));
   F=(a.*b).*cosh(b*v.').*w.'.*exp(-1i*sk*R)./(2*pi*R);
   val(tight,:)=val(tight,:)+[sum(F.*cos(m*ph),2),sum(F.*cos(m*ph).*cos(ph),2),sum(F.*sin(m*ph).*sin(ph),2)];
 end
 out(ix,:)=val;
end
K=reshape(out(:,1),sz);C=reshape(out(:,2),sz);S=reshape(out(:,3),sz);
end

function rhs=excitation(s,inc,o)
p=o.basis_order;nel=size(s.dofs,1);[t,w]=gauss(o.field_quadrature_order);
[r,z,dr,dz]=geo(s,t,1:nel);[B,~,C]=shape(t,p);ph=(0:o.rhs_phi_count-1)'*2*pi/o.rhs_phi_count;
rhs=complex(zeros(s.ndof,numel(o.m_values)));nq=numel(t);
for j=1:numel(ph)
 co=cos(ph(j));si=sin(ph(j));x=[r(:)*co,r(:)*si,z(:)];
 switch inc.type
 case {'callback','electric_field_callback'}
   if isfield(inc,'evaluate_e'),E=inc.evaluate_e(x);else,E=inc.evaluate_E_Vpm(x);end
 case 'plane_wave'
   u=reshape(inc.direction_xyz,1,3);assert(abs(norm(u)-1)<1e-8,'Plane-wave direction must be a unit vector.');
   if isfield(inc,'polarization_xyz'),pol=inc.polarization_xyz;else,pol=inc.E0_Vpm;end
   amp=1;if isfield(inc,'amplitude'),amp=inc.amplitude;end
   E=amp*exp(-s.sig*1i*s.phys.k*x*u.')*reshape(pol,1,3);
 otherwise,error('LegendreBOR:Incident','Unsupported incident field.');
 end
 assert(isequal(size(E),size(x))&&all(isfinite(E(:))),'Invalid incident field.');
 et=dr.*reshape(E(:,1)*co+E(:,2)*si,nq,nel)+dz.*reshape(E(:,3),nq,nel);
 ep=r.*reshape(-E(:,1)*si+E(:,2)*co,nq,nel);
 b=[B.'*(w.*et);C.'*(w.*ep)];ids=s.dofs.';keep=ids>0;
 col=full(sparse(ids(keep),1,b(keep),s.ndof,1));
 rhs=rhs+col*exp(-1i*o.m_values*ph(j))/numel(ph);
end
end

function [r,z,dr,dz]=geo(s,t,e)
ord=size(s.rho_coeff,2)-1;F=bsxfun(@power,t(:),0:ord);
r=F*s.rho_coeff(e,:).';z=F*s.z_coeff(e,:).';
if nargout>2
 D=[zeros(numel(t),1),F(:,1:ord).*(1:ord)];
 dr=D*s.rho_coeff(e,:).';dz=D*s.z_coeff(e,:).';
end
end

function [B,D,C]=shape(t,p)
P=[ones(size(t)),t,zeros(numel(t),max(0,p-1))];
for j=2:p,P(:,j+1)=((2*j-1)*t.*P(:,j)-(j-1)*P(:,j-1))/j;end
B=[(1-t)/2,(1+t)/2,P(:,3:p+1)-P(:,1:p-1)];
D=[-.5*ones(size(t)),.5*ones(size(t)),P(:,2:p).*(3:2:2*p-1)];
C=P(:,1:p);
end
function [x,w]=gauss(n)
persistent X W;if isempty(X),X={};W={};end
if numel(X)<n||isempty(X{n})
 b=(1:n-1)./sqrt(4*(1:n-1).^2-1);[v,d]=eig(diag(b,1)+diag(b,-1));[x,i]=sort(diag(d));
 X{n}=x;W{n}=2*v(1,i).'.^2;
end
x=X{n};w=W{n};
end

function [e,r,z,dr,dz,w,B,D,C]=sample(s,o)
e=1:size(s.dofs,1);
if ~isempty(o.member_id),j=find(strcmp(s.member_ids,o.member_id));assert(numel(j)==1,'Unknown member ID.');e=e(s.member_index==j);end
[t,w]=gauss(o.field_quadrature_order);[r,z,dr,dz]=geo(s,t,e);[B,D,C]=shape(t,s.basis_order);
end
function [a,b,d]=components(s,e,j,B,D,C)
dm=s.dofs(e,:);coef=[0;s.coefficients(:,j)];v=reshape(coef(dm.'+1),size(dm.'));p=s.basis_order+1;
a=B*v(1:p,:);b=C*v(p+1:end,:);d=D*v(1:p,:)+1i*s.options.m_values(j)*b;
end
function out=far(s,u,o)
assert(size(u,2)==3&&all(isfinite(u(:)))&&all(abs(sqrt(sum(u.^2,2))-1)<1e-7),'Expected unit observation directions.');
[e,r,z,dr,dz,w,B,D,C]=sample(s,o);F=complex(zeros(size(u)));p=s.phys;
for j=1:numel(s.options.m_values)
 m=s.options.m_values(j);[a,b]=components(s,e,j,B,D,C);
 ar=reshape(w.*dr.*a,[],1);az=reshape(w.*dz.*a,[],1);ap=reshape(w.*r.*b,[],1);
 for first=1:64:size(u,1)
  ix=first:min(first+63,size(u,1));phi=atan2(u(ix,2),u(ix,1));arg=p.k*hypot(u(ix,1),u(ix,2))*r(:).';
  scale=2*pi*exp(1i*s.sig*p.k*u(ix,3)*z(:).');
  J=@(l)(1i*s.sig)^l*exp(1i*l*phi).*besselj(l,arg);
  jp=J(m+1);jm=J(m-1);cp=scale.*(jp+jm)/2;sp=scale.*(jp-jm)/(2i);
  F(ix,:)=F(ix,:)+[cp*ar-sp*ap,sp*ar+cp*ap,(scale.*J(m))*az];
 end
end
E=-1i*s.sig*(2*pi*p.f)*p.mu_0/(4*pi)*(F-u.*sum(F.*u,2));
out=struct('E_far_xyz',E,'H_far_xyz',cross(u,E,2)/p.eta_0_imp);
end
function out=currents(s,o)
[e,r,z,dr,dz,w,B,D,C]=sample(s,o);jac=r.*hypot(dr,dz);n=o.synthesis_phi_count;
phi=2*pi*(0:n-1)/n;c=cos(phi);v=sin(phi);
ar=complex(zeros(numel(r),n));az=ar;ap=ar;div=ar;
for j=1:numel(s.options.m_values)
 [a,b,d]=components(s,e,j,B,D,C);wave=exp(1i*s.options.m_values(j)*phi);
 ar=ar+reshape(a.*dr./jac,[],1)*wave;az=az+reshape(a.*dz./jac,[],1)*wave;
 ap=ap+reshape(b.*r./jac,[],1)*wave;div=div+reshape(d./jac,[],1)*wave;
end
tile=@(x)reshape(x,[],1);h=hypot(dr,dz);
out=struct('x_global',[tile(r(:)*c),tile(r(:)*v),repmat(z(:),n,1)], ...
 'normal_global',[tile(reshape(-dz./h,[],1)*c),tile(reshape(-dz./h,[],1)*v),repmat(tile(dr./h),n,1)], ...
 'radial_index',repmat((1:numel(r))',n,1),'integration_weight',repmat(tile(w.*jac)*2*pi/n,n,1), ...
 'current',struct('j_xyz',[tile(ar.*c-ap.*v),tile(ar.*v+ap.*c),az(:)],'divergence',div(:)));
end
function out=near(s,x,o)
assert(size(x,2)==3&&isreal(x)&&all(isfinite(x(:))),'Invalid observation points.');
q=currents(s,o);E=complex(zeros(size(x)));H=E;p=s.phys;J=q.current.j_xyz;div=q.current.divergence;
el=1:size(s.rho_coeff,1);if ~isempty(o.member_id),el=el(s.member_index==find(strcmp(s.member_ids,o.member_id)));end
rr=s.rho_coeff(el,:);zz=s.z_coeff(el,:);rw=sum(abs(rr(:,2:end)),2);zw=sum(abs(zz(:,2:end)),2);
tol=64*eps(max([1;abs(rr(:));abs(zz(:))]));
for j=1:size(x,1)
 rad=hypot(x(j,1),x(j,2));z=x(j,3);
 for h=find(abs(rr(:,1)-rad)<=rw+tol & abs(zz(:,1)-z)<=zw+tol).'
   a=rr(h,:);a(1)=a(1)-rad;b=zz(h,:);b(1)=b(1)-z;
   if rw(h)>=zw(h),poly=a;else,poly=b;end
   t=roots(fliplr(poly));t=real(t(abs(imag(t))<1e-8 & abs(real(t))<=1+1e-9));
   if any(hypot(polyval(fliplr(a),t),polyval(fliplr(b),t))<=tol)
       error('LegendreBOR:SurfaceLimit','Field targets must be off the source surface; select currents for surface J.');
   end
 end
 d=x(j,:)-q.x_global;R=sqrt(sum(d.^2,2));assert(all(R>eps),'On-surface field needs a limiting integral.');
 G=q.integration_weight.*exp(-s.sig*1i*p.k*R)./(4*pi*R);grad=d.*((-1./R-s.sig*1i*p.k).*G./R);
 E(j,:)=-s.sig*1i*2*pi*p.f*p.mu_0*sum(G.*J+grad.*div/p.k^2,1);H(j,:)=sum(cross(grad,J,2),1);
end
out=struct('E_xyz',E,'H_xyz',H);
end
