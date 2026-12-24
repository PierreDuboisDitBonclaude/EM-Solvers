function f=panel_ring_field(a,xyz)
% Evaluate two azimuthal modes in the cylindrical frame of an on-axis mirror.
% coef: nr x 12 = [cos(phi) times (E,H), sin(phi) times (E,H)], demodulated.
r=hypot(xyz(:,1),xyz(:,2));ph=atan2(xyz(:,2),xyz(:,1));c=cos(ph);s=sin(ph);
if any(r<a.bounds(1)-1e-10|r>a.bounds(2)+1e-10),error('Panel:RingBounds','Illumination does not cover the reflector.');end
rr=max(a.rho(1),min(a.rho(end),r));q=interp1(a.rho,a.coef,rr,'linear');
v=(q(:,1:6).*c+q(:,7:12).*s).*exp(-1i*a.phase_z*xyz(:,3));
f.E=[v(:,1).*c-v(:,2).*s v(:,1).*s+v(:,2).*c v(:,3)];
f.H=[v(:,4).*c-v(:,5).*s v(:,4).*s+v(:,5).*c v(:,6)];
if isfield(a,'direction_cyl')
    d=interp1(a.rho,a.direction_cyl,rr,'linear');p=[d(:,1).*c-d(:,2).*s d(:,1).*s+d(:,2).*c d(:,3)];
else
    p=real(cross(f.E,conj(f.H),2));
end
len=sqrt(sum(p.^2,2));assert(all(isfinite(len)&len>0),'Undefined local propagation direction on ring.');
f.ki=p./len;
end
