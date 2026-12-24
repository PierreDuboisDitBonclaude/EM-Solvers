function [pos,j,wt,n]=panel_gap_ptd_johansen(g,E,H,ki,width,k,eta,order)
% Finite half-plane strips: Johansen IEEE TAP 44 (1996), eqs 11,16-18.
% Add the fringe currents on both faces in a common frame, then integrate
% from the leading to the opposite lip (not an infinite rim correction).
% Inputs E,H are the ORIGINAL illumination; the currents radiate the DUAL field.
% x : into strip, n : illuminated normal, t=x cross n; exp(+i omega t).
t=g.t;x=g.x;n=g.n; s0t=sum(ki.*t,2);
sx=-sum(ki.*x,2);sy=-sum(ki.*n,2); b=hypot(sx,sy);
assert(all(b>1e-12),'Johansen: incidence parallel to the gap needs a separate limiting model.');
pc=pi;if isa(k,'PanelNumber'),pc=un(PanelNumber(0,k.bits),'pi');end
phi=atan2(sy,sx);phi=phi+(phi<0).*(2*pc);c=cos(phi/2);h=sin(phi/2);
hz=sum(E.*t,2)/eta; ez=-eta*sum(H.*t,2);
A=(ez.*sin(phi)/eta-hz.*s0t.*cos(phi))./b;
C=(-ez.*h/eta+hz.*s0t.*c)./b;
[v,w]=GaussLegendreHighOrder(order,0,1);
if isa(k,'PanelNumber'),v=PanelNumber(v,k.bits);w=PanelNumber(w,k.bits);end
% x=width*v^2 removes the integrable x^(-1/2) edge singularity.
xx=width*v.'.^2; drift=s0t./b; direction=x+drift.*t;
arg=sqrt(2*k*b.*xx).*abs(c);
F=.5*panel_erfcx_ray(arg);
osc=exp(-1i*k*(1./b).*xx);
Jx=-4*(hz.*sign(c)).*F.*osc;
Jt=-4*((A.*sign(c)).*F+C./sqrt(2i*pc*k*b.*xx)).*osc;
nr=size(b,1);pos=zeros(nr*order,3);j=complex(pos);
if isa(k,'PanelNumber'),pos=PanelNumber(pos,k.bits);j=PanelNumber(j,k.bits);end
for a=1:3
    z=g.xyz(:,a)+direction(:,a).*xx;pos(:,a)=z(:);
    z=Jx.*x(:,a)+Jt.*t(:,a);j(:,a)=z(:);
end
wt=g.weight*(2*width*(v.*w)).';wt=wt(:);n=repmat(n,order,1);
end
