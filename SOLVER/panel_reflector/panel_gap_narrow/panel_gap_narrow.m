function D=panel_gap_narrow(g,E,H,ki,d,width,k,eta)
% Slit ILDC relative to a solid PEC: Shore & Yaghjian, RADC Part III (1988),
% eqs (1)-(4). The public panel API adds the missing ordinary PO term S
% for a panel baseline. No separate Johansen contribution on this gap.
% d is one unit observation direction; D omits propagation/(4*pi).
t=g.t;x=g.x;n=g.n;
if isa(k,'PanelNumber'),t=PanelNumber(t,k.bits);x=PanelNumber(x,k.bits);n=PanelNumber(n,k.bits);d=PanelNumber(d,k.bits);end
e=sum(E.*t,2);h=eta*sum(H.*t,2);
q=-ki; z0=sum(q.*t,2); v0=sum(q.*x,2); y0=sum(q.*n,2);
s0=hypot(v0,y0);assert(all(s0>1e-12),'Slit-parallel incidence is outside this ILDC domain.');
C=v0./s0; S=y0./s0;
xd=x*d.'; yd=n*d.'; td=t*d.'; a=xd./s0;
% In Part III the validated forward cone has real alpha (printed p. 6).
if any(abs(a)>=1),error('PanelGap:NarrowCone','Direction outside the real-alpha slit ILDC domain (|cos alpha| < 1).');end
sa=sqrt((1-a).*(1+a)); c=(k/2)*width.*s0;
% Conjugate the coefficients, not the incident field, for exp(+i omega t).
pc=pi;gamma=.57721566490153286;
if isa(k,'PanelNumber'),one=PanelNumber(1,k.bits);pc=un(one,'pi');gamma=un(one,'euler');end
p=log(c/4)+gamma+1i*pc/2;
T0=.5./p;
T2=-(a.^2./(2*p)-C.*a-S.^2./(2*p))/4;
T4=a.^4./(128*p)-C.*a.^3/32-(S.^2./p+C.^2-.5-.25./p).*a.^2/32 ...
    +(-.5*C.^3+(p+.25).*C).*a/16+C.^4./(128*p) ...
    +(1-1.5./p).*C.^2/64+(1./p.^2+1.5./p-2)/256;
P1=pc*(T0+c.^2.*(T2+c.^2.*T4));
P2=pc*c.^2.*S.*sa.*(-.25+c.^2.*(.5*a.^2+.5*C.*a+p-.75+.5*C.^2)/16);
% Cartesian transverse vectors avoid an artificial singularity at theta=0.
zt=t-td.*d; xt=x-xd.*d;
te=-xt+(a.*z0./s0).*zt;
D=4*sign(yd).*((h.*P1./(s0.*sa)).*te+(e.*P2./s0.^2).*zt);
end
