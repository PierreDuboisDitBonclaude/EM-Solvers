function inc=panel_pack_rings(surface,f,xyz,E,H,ring_id,phase_z)
% Coordinates and fields in the saved reflector frame, not the global frame.
% Only accept uniform azimuth and genuine co-rotating m=+/-1 illumination.
assert(isequal(size(xyz),size(E),size(H))&&size(xyz,2)==3);
id=ring_id(:);cuts=[1;find(diff(id)~=0)+1;numel(id)+1];counts=diff(cuts);
assert(all(counts==counts(1))&&counts(1)>=4,'Uniform complete rings required.');
np=counts(1);ri=cuts(1:end-1);nr=numel(ri);rho=hypot(xyz(ri,1),xyz(ri,2));
assert(all(diff(rho)>0)&&numel(unique(id(ri)))==nr,'Invalid ordered ring IDs.');
ph=atan2(xyz(:,2),xyz(:,1));c=cos(ph);s=sin(ph);
angles=reshape(exp(1i*ph),np,nr);assert(max(max(abs(angles([2:end 1],:)./angles-exp(2i*pi/np))))<1e-7,'Expected full equally spaced azimuths.');
assert(max(abs(hypot(xyz(:,1),xyz(:,2))-repelem(rho,np)))<1e-8*max(1,max(rho)));
v=[E(:,1).*c+E(:,2).*s,-E(:,1).*s+E(:,2).*c,E(:,3),H(:,1).*c+H(:,2).*s,-H(:,1).*s+H(:,2).*c,H(:,3)];
coef=complex(zeros(nr,12));residual=zeros(1,6);fits=false(1,6);
scale=[repmat(norm(E,'fro'),1,3) repmat(norm(H,'fro'),1,3)];
for j=1:6
    a=(2/np)*sum(reshape(v(:,j).*c,np,nr),1).';b=(2/np)*sum(reshape(v(:,j).*s,np,nr),1).';
    coef(:,j)=a;coef(:,j+6)=b;
    err=norm(v(:,j)-repelem(a,np).*c-repelem(b,np).*s);amplitude=norm(v(:,j));
    residual(j)=err/max(realmin,amplitude);
    fits(j)=err<=1e-5*amplitude+64*eps*scale(j);
end
assert(all(fits),'Higher incident modes require a general field provider. Residual %g.',max([0 residual(~fits)]));
inc=struct('surface_id',surface.id,'surface_snapshot',surface,'frequency_hz',f,'bounds',PanelSet('bounds',surface),'rho',rho,'phase_z',phase_z, ...
    'coef',coef.*exp(1i*phase_z*xyz(ri,3)),'relative_residual',residual);
end
