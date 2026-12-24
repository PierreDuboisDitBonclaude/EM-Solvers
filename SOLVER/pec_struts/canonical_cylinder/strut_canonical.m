function src=strut_canonical(A,B,r,source,p,o)
% PEC mantle only. exp(+iwt), incident propagation +ki, outgoing Hankel-2.
R=StrutSet('frame',B-A);u=R(:,3)';L=norm(B-A);
% The projected frame x axis fixes the circumferential quadrature origin.
ex=[1 0 0]-u(1)*u;
if norm(ex)>1e-10,R(:,1)=ex.'/norm(ex);R(:,2)=cross(R(:,3),R(:,1));end
[z,w]=GaussLegendreHighOrder(o.axial_points,0,L);phi=(0:o.phi_points-1)'*2*pi/o.phi_points;
[a,b]=ndgrid(phi,z);ang=a(:);along=b(:);
n=[cos(ang) sin(ang)]*R(:,1:2)';t=[-sin(ang) cos(ang)]*R(:,1:2)';
x=A+along*u+r*n;
extended=~strcmp(o.precision,'fp64_compat');bits=53;
if extended
    modespec={'fp64_scaled','double_double','quad_double','mpfr'};b=[53 106 212 o.precision_bits];bits=b(strcmp(o.precision,modespec));
    castq=@(v)PanelNumber(v,bits);piq=un(castq(1),'pi');k=2*piq*p.f/p.c;
else,castq=@(v)v;piq=pi;k=p.k;end
if strcmp(source.kind,'plane_wave')
    % A single plane wave has a known propagation direction. For a supplied
    % beam spectrum, first sum its E/H on the mantle (the branch below).
    assert(size(source.direction,1)==1,'A plane wave has one direction. For a beam use kind=pwe.');
    D=source.direction;E0=source.E0;assert(isequal(size(D),size(E0))&&size(D,2)==3&&isreal(D)&&all(isfinite(D(:)))&&all(isfinite(E0(:))));
    assert(all(abs(sum(D.^2,2)-1)<1e-9)&&all(abs(sum(D.*E0,2))<=1e-10*sqrt(sum(abs(E0).^2,2))));
    if isfield(source,'k'),assert(abs(source.k-p.k)<5e-8*p.k,'Spectrum frequency mismatch.');end
    org=[0 0 0];if isfield(source,'origin_m'),org=source.origin_m;end
    K=D*R;h=K(:,3);sn=hypot(K(:,1),K(:,2));assert(all(sn>1e-9),'Axial grazing incidence: use BOR-MoM RWG.');
    v=k*r*sn;eta=4*piq*p.c/10000000;H0=cross(castq(D),castq(E0),2)/eta;ez=castq(E0)*u'/eta;hz=H0*u';
    modes=-o.series_order:o.series_order;Z=castq(complex(zeros(size(D,1),numel(modes))));F=Z;
    alpha=atan2(K(:,2),K(:,1));
    for j=1:numel(modes)
        m=modes(j);H=hk(m,v);Hp=(hk(m-1,v)-hk(m+1,v))/2;
        ang0=(-1i)^m*exp(-1i*m*castq(alpha));te=2i./(piq*v.*Hp);
        Z(:,j)=ang0.*(2*ez./(piq*v.*sn.*H)-m*h./(v.*sn).*te.*hz);
        F(:,j)=ang0.*te.*hz;
    end
    phase=exp(-1i*k*(castq(A-org+z(:)*u)*D'));az=exp(1i*castq(phi)*modes);
    zj=az*(phase*Z).';fj=az*(phase*F).';J=zj(:)*u+fj(:).*t;
else
field=strut_incident(source,x,p);flux=real(cross(field.E,conj(field.H),2));mag=sqrt(sum(flux.^2,2));active=any(field.E~=0|field.H~=0,2);
assert(all(mag(active)>0),'Local direction undefined for zero real Poynting flux. Use BOR-MoM RWG for this field.');
K=flux(active,:)./mag(active);h=K*u';q=K-h.*u;sn=sqrt(sum(q.^2,2));
assert(all(sn>1e-9),'Axial grazing incidence is outside this canonical implementation; use BOR-MoM RWG.');
v=k*r*sn;phase=exp(1i*k*r*sum(castq(K).*n(active,:),2));
ez=(castq(field.E(active,:))*u').*phase/(4*piq*p.c/10000000);hz=(castq(field.H(active,:))*u').*phase;
c=sum(q.*n(active,:),2)./sn;ss=-sum(q.*t(active,:),2)./sn;alpha=castq(atan2(ss,c));
Jz=castq(complex(zeros(size(sn))));Jphi=Jz;
for m=-o.series_order:o.series_order
    H=hk(m,v);Hp=(hk(m-1,v)-hk(m+1,v))/2;
    tm=2./(piq*v.*sn.*H);te=2i./(piq*v.*Hp);
    a=(-1i)^m*exp(1i*m*alpha);
    Jz=Jz+a.*(tm.*ez-(m*h./(v.*sn)).*te.*hz);
    Jphi=Jphi+a.*te.*hz;
end
J=castq(complex(zeros(size(x))));J(active,:)=Jz*u+Jphi.*t(active,:);
end
jd=double(J);assert(all(isfinite(jd(:))),'Cylinder series is not numerically resolved at this radius/incidence/order.');
src=struct('xyz_m',x,'J_Apm',jd,'dS_m2',repelem(w(:),o.phi_points)*(2*pi*r/o.phi_points));
if extended,src.J_Apm_precision_components=payload(J);end
end
function h=hk(m,v)
if isa(v,'PanelNumber'),h=v;h.wire=strut_hankel(m,v.bits,v.wire);else,h=besselh(m,2,v);end
end
