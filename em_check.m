function results=em_check()
% Small serial execution checks only, not production quadrature or modal limits.
% Run em_setup first. Each result is a numeric signature for regression checks.
c=299792458; mu=4*pi*1e-7; f=2e9; k=2*pi*f/c;
p=struct('f',f,'c',c,'k',k,'lambda',c/f,'mu_0',mu,'eps_0',1/(mu*c*c),...
    'epsilon_0',1/(mu*c*c),'eta_0_imp',mu*c,'eta_0_admit',1/(mu*c));
o=struct('backend','mcode_serial','precision','fp64_compat');
g=struct('position_xyz_m',[0 0 0],'rotation_local_to_global',eye(3),...
    'taper_db',-12,'taper_angle_deg',12,'polarization','rhcp','radiated_power_w',1,...
    'field_model','gaussian_nearfield_heras_csp');
t=struct('xyz_m',[.02 .01 .9;.03 -.02 1.2],'normal_xyz',[0 0 -1;0 0 -1]);
near=o;near.evaluation='near';near.calculate_current=true;
a=gaussian_source(g,t,p,near);
results.gaussian_source=a.J_Apm;
legacy=g;legacy.phase_reference='drd_legacy';
b=gaussian_source(legacy,t,p,near);
assert(strcmp(a.phase_reference,'standard_180')&&isequal(a.E_Vpm,-b.E_Vpm) ...
    &&isequal(a.H_Apm,-b.H_Apm)&&isequal(a.J_Apm,-b.J_Apm));
phi=(0:15)'*2*pi/16;
s=struct('xyz_m',[.02*cos(phi),.02*sin(phi),.03*ones(16,1)],...
    'J_Apm',repmat([1 .3i 0],16,1),'dS_m2',ones(16,1)*1e-4,'ring_id',ones(16,1));
d=struct('direction_xyz',[0 0 1;.1 0 sqrt(.99)],'observation_radius_m',1);
go=o;go.algorithm='direct';go.calculate_electric=true;go.calculate_current=true;
a=green_surface_transfer(s,t,p,go);results.green_surface_transfer=a.J_Apm;
fo=o;fo.algorithm='direct';fo.output='pattern';
a=farfield_from_currents(s,d,p,fo);results.farfield_from_currents=a.E_radiation_V;
b=farfield_rotational_bessel(s,d,p,o);results.farfield_rotational_bessel=b.E_radiation_V;
v=field_combine({1,2},[1;1i],p,o);results.field_combine=v.payload;
x=struct('center_xyz_m',[0 0 0],'order_N',6,'minimum_sphere_radius_m',.037);
model=swe_from_currents(s,x,p,o);results.swe_from_currents=model.Q;
model2=imported_swe(struct('Q',model.Q),p,o);results.imported_swe=model2.Q;
raw=complex(zeros(2,3));raw(2,2)=.5+.25i;
one=imported_swe(struct('Q_prime',raw),p,o);
assert(isequal(one.Q,sqrt(8*pi)*raw)&&abs(one.total_power_w-4*pi*sum(abs(raw(:)).^2))<1e-12);
ev=o;ev.operation='far_pattern';
a=swe_field(model,d,p,ev);results.swe_field=a.E_radiation_V;
lo=o;lo.expansion=struct('center_xyz_m',[0 0 0],'order_N',6);
a=local_spherical_transfer(s,struct('xyz_m',[.001 0 .002;.002 .001 .003],'ring_id',[1;2]),p,lo);
results.local_spherical_transfer=a.E_Vpm;
edge=struct('xyz_m',s.xyz_m,'normal_xyz',repmat([0 0 1],16,1),...
    'inward_tangent_xyz',[-cos(phi),-sin(phi),zeros(16,1)],...
    'edge_tangent_xyz',[-sin(phi),cos(phi),zeros(16,1)],...
    'direction_to_source_xyz',repmat([0 0 -1],16,1),...
    'incident_E_Vpm',repmat([1 .2i 0],16,1),'incident_H_Apm',repmat([-.2i 1 0]/p.eta_0_imp,16,1),...
    'dl_m',ones(16,1)*2*pi*.02/16,'group_id',ones(16,1));
eo=o;eo.mode='near';a=ptd_shore_yaghjian(edge,t,p,eo);results.ptd_shore_yaghjian=a.E_Vpm;
fprintf('Field and wave checks complete.\n');
surf=struct('id','m','name','mirror','coordinate_system_id','world','profile',struct('kind','plane'),...
    'rim',struct('outer',struct('kind','circle','radius_m',.14)),'reference',struct('mode','vertex'),...
    'orientation',struct('surface_1_normal_sign',1,'active_surface',1));
pan=PanelSet('create',surf,'test',[.06 .14],[1 2],.014,.003,[0 9]);
pw=@(r)panel_plane_wave(r,f,[0 0 -1],[1 .3i 0]);
po=struct('order',[2 2 2],'max_order',[2 2 2],'backend','mcode_serial','convergence',false);
a=panel_reflector(pan,pw,d.direction_xyz,f,po);results.panel_reflector=a.E;
struts=StrutSet('manual','test','world',[0 0 0],[.1 0 0],.003);
inc=struct('kind','plane_wave','direction',[0 0 -1],'E0',[1 0 0]);
a=pec_struts(struts,inc,d.direction_xyz,f,struct('convergence',false,'axial_points',6,'phi_points',8));
results.pec_struts=a.E;
fprintf('Panel and strut checks complete.\n');
bo=struct('backend','mcode_serial','phi_count',8,'rhs_phi_count',8,'synthesis_phi_count',16,...
    'meridian_segment_count',6,'quadrature_order',2,'field_quadrature_order',2,...
    'singular_quadrature_order',3,'near_quadrature_order',3,'time_convention','exp(-iwt)');
wave=struct('type','plane_wave','direction_xyz',[0 0 -1],'polarization_xyz',[1 0 0],'amplitude',1);
m=struct('id','A','profile_rho_z_m',[.011 .001;.027 .003;.045 .008],...
    'options',struct('closed_thickness_m',.006,'closed_offset_sign',1));
m2=m;m2.id='B';m2.profile_rho_z_m(:,2)=.055-m.profile_rho_z_m(:,2);
for kind={'open','closed'}
    name=['bor_mom_' kind{1} '_pec'];
    a=feval(name,struct('profile_rho_z_m',m.profile_rho_z_m,'incident',wave),struct(),p,bo);
    results.(name)=a.diagnostics.modal_relative_residual;
    name=['bor_mom_' kind{1} '_cluster'];
    a=feval(name,struct('members',{{m,m2}},'incident',wave),struct(),p,bo);
    results.(name)=a.diagnostics.modal_relative_residual;
end
h=linspace(0,pi,21)';q=.05*[sin(h) cos(h)];q([1 end],1)=0;
wave=struct('type','plane_wave','direction_xyz',[0 0 -1],'E0_Vpm',[1 0 0]);
src=struct('profile_rho_z_m',q,'incident',wave);
bo=struct('surface_kind','closed','meridian_segment_count',4,'basis_order',2,'backend','mcode_serial',...
    'phi_count',16,'rhs_phi_count',8,'quadrature_order',3,'near_quadrature_order',4,'singular_quadrature_order',5);
a=bor_mom_legendre(src,struct(),struct('f',f),bo);
results.bor_mom_legendre=a.diagnostics.modal_relative_residual;
fprintf('BOR checks complete.\n');
P=mom3d_geometry('sphere',.05,1,2);src=struct('patches',{P},'illumination',inc);
mo=struct('basis_order',1,'q',3,'near_q',4,'self_q',5,'estimate_error',false,'backend','mcode_serial');
for name={'mom3d_legendre','mlfmm3d_legendre'}
    a=feval(name{1},src,struct('direction_xyz',d.direction_xyz),struct('f',f),mo);
    results.(name{1})=a.farfield.E_far_xyz;
end
names=fieldnames(results);assert(numel(names)==19);
for j=1:numel(names)
    v=results.(names{j});assert(isnumeric(v)&&~isempty(v)&&all(isfinite(v(:))),names{j});
end
fprintf('19 solver entry points executed. No convergence claim.\n');
end
