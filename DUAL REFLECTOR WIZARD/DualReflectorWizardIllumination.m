% Modified for standalone use: square-root ring rule renamed to sqrt_ring.
function illumination = DualReflectorWizardIllumination( ...
        wizard, geometry, source, options)
%DUALREFLECTORWIZARDILLUMINATION Analyze source power around wizard geometry.
%   This function is deliberately separate from DualReflectorWizard. It
%   calls the public gaussian_source or swe_field API and never changes the
%   optical construction or the saved antenna geometry.
%
%   SOURCE.kind:
%       gaussian_nearfield  finite-distance Gaussian field on secondary
%       gaussian_farfield   Gaussian far-field approximation on secondary
%       swe                 outgoing Hansen SWE supplied as SOURCE.model
%
%   Gaussian SOURCE fields are frequency_hz, taper_db, polarization, and
%   optionally taper_angle_deg, radiated_power_w, and field_model.

if nargin < 4 || isempty(options), options = struct(); end
validate_inputs(wizard,geometry,source,options);
started = tic;

kind = source_kind(source);
frequency_hz = positive_scalar(required_field(source,'frequency_hz'), ...
    'source.frequency_hz');
phys = physical_constants(frequency_hz);
[pose,geometric_source] = resolve_source_pose(geometry,options);
[secondary_id,secondary_grid] = secondary_discretization(geometry,options);
surface = RotationalSymmetricDiscretize(geometry,secondary_id,secondary_grid);
target = struct('xyz_m',surface.points_global_m, ...
    'normal_xyz',surface.normals_global);

switch kind
    case {'gaussian_nearfield','gaussian_farfield'}
        [surface_field,surface_info,solver_source] = gaussian_surface( ...
            wizard,source,pose,target,phys,kind,options);
        declared_total_w = solver_source.radiated_power_w;
        declared_total_method = 'gaussian_source.radiated_power_w';
    case 'swe'
        require_function('swe_field');
        solver_options = nested_options(options,'swe_surface_options');
        solver_options.operation = 'surface';
        [surface_field,surface_info] = swe_field( ...
            source.model,target,phys,solver_options);
        solver_source = source.model;
        [declared_total_w,declared_total_method] = swe_declared_power(source);
end

incident_w = integrate_incident_power(surface_field,surface);
[angular,angular_info] = angular_power_distribution( ...
    wizard,kind,source,solver_source,pose,phys,options);
if isempty(declared_total_w)
    total_w = angular.total_w;
    total_method = 'integrated far-field angular power';
else
    total_w = declared_total_w;
    total_method = declared_total_method;
end
if total_w <= 0 || ~isfinite(total_w)
    error('DualReflectorWizardIllumination:Power','Total source power is invalid.');
end
if incident_w > total_w*(1+1e-5)
    error('DualReflectorWizardIllumination:PowerBalance', ...
        ['Integrated secondary power exceeds total source power. ', ...
         'Check source normalization, geometry orientation, and discretization.']);
end
incident_w = min(incident_w,total_w);
spillover_w = total_w-incident_w;

angular_scale = total_w/angular.total_w;
raw_between_w = angular.between_secondary_and_primary_w*angular_scale;
raw_outside_w = angular.outside_primary_w*angular_scale;
raw_spillover_w = raw_between_w+raw_outside_w;
if raw_spillover_w > 0
    between_w = spillover_w*raw_between_w/raw_spillover_w;
    outside_w = spillover_w*raw_outside_w/raw_spillover_w;
else
    between_w = 0;
    outside_w = spillover_w;
end

power = struct();
power.total_source_w = total_w;
power.total_source_percent = 100;
power.incident_on_secondary_w = incident_w;
power.incident_on_secondary_percent = 100*incident_w/total_w;
power.total_spillover_w = spillover_w;
power.total_spillover_percent = 100*spillover_w/total_w;
power.between_secondary_and_primary_rim_w = between_w;
power.between_secondary_and_primary_rim_percent = 100*between_w/total_w;
power.outside_primary_rim_w = outside_w;
power.outside_primary_rim_percent = 100*outside_w/total_w;
power.balance_sum_w = incident_w+between_w+outside_w;
power.balance_error_w = power.balance_sum_w-total_w;
power.balance_relative_error = power.balance_error_w/total_w;

illumination = struct();
illumination.format = 'dual_reflector_wizard_illumination';
illumination.schema_version = '1.0.0';
illumination.wizard_system_type = wizard.system.type;
illumination.geometry_id = geometry.id;
illumination.source = source_summary(solver_source,kind,frequency_hz);
illumination.angular_boundaries = struct( ...
    'secondary_rim_half_angle_deg',wizard.angles.feed_to_secondary_rim_deg, ...
    'primary_rim_half_angle_deg',wizard.angles.feed_to_primary_rim_deg);
illumination.power = power;
illumination.surface = struct( ...
    'reflector_id',secondary_id, ...
    'point_count',surface.point_count, ...
    'radial_count',surface.radial_count, ...
    'azimuth_reference',surface.azimuth_reference, ...
    'azimuth_rule',surface.azimuth_rule, ...
    'integrated_area_m2',surface.total_area_m2);
illumination.diagnostics = struct( ...
    'total_power_method',total_method, ...
    'surface_solver',surface_info, ...
    'angular_integration',angular_info, ...
    'geometric_source',geometric_source, ...
    'elapsed_seconds',toc(started));
end

function [field,info,solver_source] = gaussian_surface( ...
        wizard,source,pose,target,phys,kind,options)
require_function('gaussian_source');
solver_source = struct();
solver_source.position_xyz_m = pose.position_xyz_m;
solver_source.rotation_local_to_global = pose.rotation_local_to_global;
solver_source.taper_db = finite_scalar(required_field(source,'taper_db'), ...
    'source.taper_db');
solver_source.taper_angle_deg = option_value(source,'taper_angle_deg', ...
    wizard.angles.feed_to_secondary_rim_deg);
positive_scalar(solver_source.taper_angle_deg,'source.taper_angle_deg');
solver_source.polarization = option_text(source,'polarization','linear_x');
solver_source.phase_reference = option_text(source,'phase_reference','standard_180');
solver_source.radiated_power_w = option_value(source,'radiated_power_w',4*pi);
positive_scalar(solver_source.radiated_power_w,'source.radiated_power_w');
if strcmp(kind,'gaussian_nearfield')
    solver_source.field_model = option_text(source,'field_model', ...
        'gaussian_nearfield_heras_csp');
    evaluation = 'near';
else
    solver_source.field_model = 'gaussian_farfield';
    evaluation = 'far';
end
solver_options = nested_options(options,'gaussian_surface_options');
solver_options.evaluation = evaluation;
solver_options.calculate_current = true;
[field,info] = gaussian_source(solver_source,target,phys,solver_options);
end

function [angular,info] = angular_power_distribution( ...
        wizard,kind,source,solver_source,pose,phys,options)
theta_count = option_integer(options,'angular_theta_count',64,8);
phi_count = option_integer(options,'angular_phi_count',128,8);
radius = option_value(options,'angular_radius_m',1);
positive_scalar(radius,'options.angular_radius_m');
[mu,wmu] = GaussLegendreHighOrder(theta_count,-1,1);
phi = (0:phi_count-1).'*(2*pi/phi_count);
mu_points = kron(mu(:),ones(phi_count,1));
phi_points = repmat(phi,theta_count,1);
sin_theta = sqrt(max(0,1-mu_points.^2));
directions_local = [sin_theta.*cos(phi_points), ...
    sin_theta.*sin(phi_points),mu_points];
directions_global = directions_local*pose.rotation_local_to_global.';
weights = kron(wmu(:),ones(phi_count,1))*(2*pi/phi_count);

switch kind
    case {'gaussian_nearfield','gaussian_farfield'}
        require_function('gaussian_source');
        points = bsxfun(@plus,pose.position_xyz_m,radius*directions_global);
        angular_options = nested_options(options,'gaussian_angular_options');
        angular_options.evaluation = 'far';
        angular_options.calculate_current = false;
        [far_field,solver_info] = gaussian_source( ...
            solver_source,struct('xyz_m',points),phys,angular_options);
        flux = radial_flux(far_field.E_Vpm,far_field.H_Apm,directions_global)*radius^2;
    case 'swe'
        require_function('swe_field');
        angular_options = nested_options(options,'swe_angular_options');
        angular_options.operation = 'far_pattern';
        [far_field,solver_info] = swe_field(source.model, ...
            struct('direction_xyz',directions_global),phys,angular_options);
        flux = radial_flux(far_field.E_radiation_V, ...
            far_field.H_radiation_A,directions_global);
end
flux = max(real(flux),0);
theta_deg = acos(max(-1,min(1,mu_points)))*180/pi;
secondary_angle = wizard.angles.feed_to_secondary_rim_deg;
primary_angle = wizard.angles.feed_to_primary_rim_deg;
if primary_angle < secondary_angle
    error('DualReflectorWizardIllumination:Angles', ...
        'Primary-rim angle must not be smaller than secondary-rim angle.');
end
total = sum(flux.*weights);
inside_secondary = sum(flux(theta_deg<=secondary_angle).* ...
    weights(theta_deg<=secondary_angle));
between_mask = theta_deg>secondary_angle & theta_deg<=primary_angle;
between = sum(flux(between_mask).*weights(between_mask));
outside = total-inside_secondary-between;
outside = max(outside,0);

angular = struct('total_w',total, ...
    'inside_secondary_cone_w',inside_secondary, ...
    'between_secondary_and_primary_w',between, ...
    'outside_primary_w',outside);
info = struct('theta_count',theta_count,'phi_count',phi_count, ...
    'direction_count',numel(weights), ...
    'quadrature','high-order Gauss-Legendre in cos(theta) x periodic phi', ...
    'solver',solver_info,'raw_power',angular);
end

function power = integrate_incident_power(field,surface)
if ~isfield(field,'E_Vpm') || ~isfield(field,'H_Apm')
    error('DualReflectorWizardIllumination:Field', ...
        'The surface solver did not return E_Vpm and H_Apm.');
end
flux = radial_flux(field.E_Vpm,field.H_Apm,surface.normals_global);
incident_density = max(-real(flux),0);
power = sum(incident_density.*surface.weights_m2);
end

function value = radial_flux(E,H,direction)
value = 0.5*sum(cross(E,conj(H),2).*direction,2);
end

function [id,grid] = secondary_discretization(geometry,options)
id = '';
if isfield(options,'secondary_reflector_id') && ...
        ~isempty(options.secondary_reflector_id)
    id = char(options.secondary_reflector_id);
elseif isfield(geometry,'dual_reflector_wizard') && ...
        isfield(geometry.dual_reflector_wizard,'component_ids')
    id = geometry.dual_reflector_wizard.component_ids.secondary;
elseif numel(geometry.reflectors)>=2
    id = geometry.reflectors{2}.id;
end
if isempty(id)
    error('DualReflectorWizardIllumination:Geometry', ...
        'The secondary reflector cannot be identified.');
end

if isfield(options,'secondary_discretization') && ...
        ~isempty(options.secondary_discretization)
    grid = options.secondary_discretization;
    return;
end
grid = [];
for index=1:numel(geometry.discretizations)
    candidate=geometry.discretizations{index};
    if strcmp(candidate.reflector_id,id), grid=candidate; break; end
end
if isempty(grid)
    grid=struct('radial_count',36,'azimuth_reference',144, ...
        'azimuth_rule','sqrt_ring');
end
end

function [pose,summary] = resolve_source_pose(geometry,options)
source_id = '';
if isfield(options,'geometric_source_id') && ~isempty(options.geometric_source_id)
    source_id=char(options.geometric_source_id);
elseif isfield(geometry,'dual_reflector_wizard')
    source_id=geometry.dual_reflector_wizard.component_ids.source;
elseif ~isempty(geometry.sources)
    source_id=geometry.sources{1}.id;
end
source_geometry=find_item(geometry.sources,source_id,'source');
resolved=AntennaGeometryResolve(geometry);
transform=find_item(resolved.coordinate_systems, ...
    source_geometry.coordinate_system_id,'coordinate system');
R=transform.rotation_to_global;
position=reshape(transform.translation_to_global_m,1,3)+ ...
    reshape(source_geometry.phase_center_local_m,1,3)*R.';
z=(R*reshape(source_geometry.axis_local,3,1)); z=z/norm(z);
x=R*[1;0;0]; x=x-z*dot(z,x);
if norm(x)<1e-12
    x=R*[0;1;0]; x=x-z*dot(z,x);
end
x=x/norm(x); y=cross(z,x); y=y/norm(y); x=cross(y,z);
rotation=[x,y,z];
pose=struct('position_xyz_m',position, ...
    'rotation_local_to_global',rotation,'axis_global',z.');
summary=struct('id',source_geometry.id,'position_xyz_m',position, ...
    'axis_global',z.');
end

function item = find_item(items,id,label)
item=[];
for index=1:numel(items)
    if strcmp(items{index}.id,id), item=items{index}; return; end
end
if isempty(item)
    error('DualReflectorWizardIllumination:Geometry','Unknown %s id: %s.',label,id);
end
end

function [power,method] = swe_declared_power(source)
if isfield(source,'radiated_power_w') && ~isempty(source.radiated_power_w)
    power=positive_scalar(source.radiated_power_w,'source.radiated_power_w');
    method='source.radiated_power_w'; return;
end
model=source.model;
for name={'total_power_w','radiated_power_w'}
    if isfield(model,name{1}) && ~isempty(model.(name{1}))
        power=positive_scalar(model.(name{1}),['source.model.' name{1}]);
        method=['source.model.' name{1}]; return;
    end
end
if isfield(model,'Q') && isnumeric(model.Q)
    power=0.5*sum(abs(model.Q(:)).^2);
    if isfinite(power) && power>0
        method='0.5*sum(abs(Hansen Q).^2)'; return;
    end
end
power=[];
method='not_declared';
end

function summary = source_summary(solver_source,kind,frequency)
summary=struct('kind',kind,'frequency_hz',frequency);
if any(strcmp(kind,{'gaussian_nearfield','gaussian_farfield'}))
    summary.taper_db=solver_source.taper_db;
    summary.taper_angle_deg=solver_source.taper_angle_deg;
    summary.polarization=solver_source.polarization;
    summary.phase_reference=solver_source.phase_reference;
    summary.radiated_power_w=solver_source.radiated_power_w;
else
    summary.coefficient_type='Hansen Q';
end
end

function kind = source_kind(source)
kind=lower(strtrim(char(required_field(source,'kind'))));
if any(strcmp(kind,{'gaussian_near','nearfield_gaussian'}))
    kind='gaussian_nearfield';
elseif any(strcmp(kind,{'gaussian_far','farfield_gaussian'}))
    kind='gaussian_farfield';
elseif any(strcmp(kind,{'imported_swe','spherical_wave_expansion'}))
    kind='swe';
end
if ~any(strcmp(kind,{'gaussian_nearfield','gaussian_farfield','swe'}))
    error('DualReflectorWizardIllumination:SourceKind', ...
        'Use gaussian_nearfield, gaussian_farfield, or swe.');
end
if strcmp(kind,'swe') && (~isfield(source,'model') || ~isstruct(source.model))
    error('DualReflectorWizardIllumination:Source','source.model is required for SWE.');
end
end

function phys = physical_constants(frequency)
c0=299792458; mu0=4*pi*1e-7; epsilon0=1/(mu0*c0^2);
phys=struct('frequency_hz',frequency,'f',frequency, ...
    'c0',c0,'c',c0,'mu_0',mu0,'epsilon_0',epsilon0,'eps_0',epsilon0, ...
    'omega',2*pi*frequency,'k',2*pi*frequency/c0, ...
    'eta_0_imp',sqrt(mu0/epsilon0), ...
    'eta_0_admit',sqrt(epsilon0/mu0), ...
    'lambda_m',c0/frequency,'lambda',c0/frequency);
end

function validate_inputs(wizard,geometry,source,options)
if ~isstruct(wizard)||~isscalar(wizard)||~isfield(wizard,'format')|| ...
        ~strcmp(wizard.format,'dual_reflector_wizard')
    error('DualReflectorWizardIllumination:Wizard','Invalid wizard result.');
end
if ~isstruct(geometry)||~isscalar(geometry)||~isfield(geometry,'format')|| ...
        ~strcmp(geometry.format,'antenna_geometry')
    error('DualReflectorWizardIllumination:Geometry','Invalid antenna geometry.');
end
if ~isstruct(source)||~isscalar(source)
    error('DualReflectorWizardIllumination:Source','source must be one scalar struct.');
end
if ~isstruct(options)||~isscalar(options)
    error('DualReflectorWizardIllumination:Options','options must be one scalar struct.');
end
end

function require_function(name)
if exist(name,'file')~=2
    error('DualReflectorWizardIllumination:MissingSolver', ...
        'Required public solver API is not on the path: %s.',name);
end
end

function value = nested_options(options,name)
value=struct();
if isfield(options,name)&&~isempty(options.(name)), value=options.(name); end
if ~isstruct(value)||~isscalar(value)
    error('DualReflectorWizardIllumination:Options','%s must be one scalar struct.',name);
end
end

function value = required_field(s,name)
if ~isfield(s,name)||isempty(s.(name))
    error('DualReflectorWizardIllumination:MissingField','Missing field: %s.',name);
end
value=s.(name);
end

function value = option_value(s,name,fallback)
value=fallback;
if isfield(s,name)&&~isempty(s.(name)), value=s.(name); end
end

function value = option_text(s,name,fallback)
value=option_value(s,name,fallback);
if isstring(value)&&isscalar(value), value=char(value); end
if ~ischar(value)||isempty(strtrim(value))
    error('DualReflectorWizardIllumination:Text','%s must be text.',name);
end
value=strtrim(value);
end

function value = option_integer(s,name,fallback,minimum)
value=option_value(s,name,fallback);
if ~isnumeric(value)||~isscalar(value)||~isfinite(value)|| ...
        value~=round(value)||value<minimum
    error('DualReflectorWizardIllumination:Integer', ...
        '%s must be an integer >= %d.',name,minimum);
end
value=double(value);
end

function value = positive_scalar(value,label)
value=finite_scalar(value,label);
if value<=0
    error('DualReflectorWizardIllumination:Number','%s must be positive.',label);
end
end

function value = finite_scalar(value,label)
if ~isnumeric(value)||~isscalar(value)||~isfinite(value)
    error('DualReflectorWizardIllumination:Number','%s must be finite.',label);
end
value=double(value);
end
