function [result,meta]=em_example(backend,nr,np,N)
% Synthetic PEC disk, global frame. Scattered field only. Run em_setup first.
if nargin<1,backend='mcode_serial';end
if nargin<2,nr=5;end
if nargin<3,np=48;end
if nargin<4,N=12;end
assert(np>=2*N+1,'Increase the number of azimuth samples.');
c=299792458;mu=4*pi*1e-7;f=2e9;
p=struct('f',f,'c',c,'k',2*pi*f/c,'lambda',c/f,'mu_0',mu,...
    'eps_0',1/(mu*c*c),'eta_0_imp',mu*c,'eta_0_admit',1/(mu*c));
g=struct('position_xyz_m',[0 0 -.4],'rotation_local_to_global',eye(3),...
    'taper_db',-12,'taper_angle_deg',12,'polarization','rhcp',...
    'radiated_power_w',1,'field_model','gaussian_nearfield_heras_csp');
[r,w]=GaussLegendreHighOrder(nr,0,.1);
[phi,id]=ndgrid(2*pi*(0:np-1)/np,1:nr);
rho=r(id(:));ang=phi(:);
t.xyz_m=[rho.*cos(ang),rho.*sin(ang),zeros(numel(id),1)];
t.normal_xyz=repmat([0 0 -1],numel(id),1);
t.dS_m2=rho.*w(id(:))*2*pi/np;
assert(abs(sum(t.dS_m2)-pi*.1^2)<1e-12);
o=struct('backend',backend,'precision','fp64_compat');
a=o;a.evaluation='near';a.calculate_current=true;
[illum,meta.feed]=gaussian_source(g,t,p,a);
s=struct('xyz_m',t.xyz_m,'J_Apm',illum.J_Apm,'dS_m2',t.dS_m2,'ring_id',id(:));
x=struct('center_xyz_m',[0 0 0],'order_N',N,'minimum_sphere_radius_m',.1);
[model,meta.projection]=swe_from_currents(s,x,p,o);
assert(~meta.projection.spectrum.restricted);
theta=(-30:5:30)';
d=struct('direction_xyz',[sind(theta),zeros(size(theta)),-cosd(theta)],'observation_radius_m',1);
b=o;b.operation='far_pattern';
[ff,meta.synthesis]=swe_field(model,d,p,b);
ref=struct('algorithm','direct','output','pattern','backend','mcode_serial','precision','fp64_compat');
direct=farfield_from_currents(s,d,p,ref);
result=struct('theta_deg',theta,'swe_V',ff.E_radiation_V,'direct_V',direct.E_radiation_V);
result.relative_error=norm(result.swe_V-result.direct_V,'fro')/norm(result.direct_V,'fro');
assert(isfinite(result.relative_error));
fprintf('Disk: %d x %d, N=%d, complex SWE vs direct relative error %.6g\n',nr,np,N,result.relative_error);
end
