function wizard = DualReflectorWizard(system_type, inputs)
%DUALREFLECTORWIZARD Construct a classical dual-reflector optical design.
%   WIZARD = DUALREFLECTORWIZARD(TYPE, INPUTS) supports cassegrain,
%   gregorian, and ringfocus. It performs geometry only: no source model,
%   frequency, taper, field, current, or power calculation is included.

if nargin < 1 || isempty(system_type), system_type = 'cassegrain'; end
if nargin < 2 || isempty(inputs), inputs = struct(); end
if ~isstruct(inputs) || ~isscalar(inputs)
    error('DualReflectorWizard:Inputs', 'inputs must be one scalar struct.');
end

system_type = normalize_system_type(system_type);
normalized = normalize_inputs(system_type, inputs);
if strcmp(system_type, 'ringfocus')
    wizard = construct_ringfocus(normalized);
else
    wizard = construct_classical(system_type, normalized);
end
resolved_inputs = wizard.inputs;

wizard.format = 'dual_reflector_wizard';
wizard.schema_version = '1.0.0';
wizard.system = struct('type', system_type);
wizard.coordinates = struct( ...
    'radial_coordinate', 'rho', ...
    'axial_coordinate', 'z', ...
    'origin', 'primary_vertex_axial_plane', ...
    'axial_direction', 'toward_primary_focus', ...
    'length_unit', 'm', ...
    'angle_unit', 'deg');
wizard.inputs = normalized;
resolved_names = fieldnames(resolved_inputs);
for resolved_index = 1:numel(resolved_names)
    wizard.inputs.(resolved_names{resolved_index}) = ...
        resolved_inputs.(resolved_names{resolved_index});
end
wizard.validity = validate_result(wizard);
end

function wizard = construct_classical(system_type, in)
D1 = in.main_diameter_m;
R1 = D1 / 2;
f1 = in.main_focal_ratio * D1;
R2 = in.secondary_diameter_m / 2;
primary_sag = R1^2 / (4 * f1);
primary_at_secondary_rim = (f1 - primary_sag) * in.secondary_diameter_m / D1;

if strcmp(in.definition_mode, 'feed_half_angle')
    angle = in.feed_half_angle_deg * pi / 180;
    if strcmp(system_type, 'cassegrain')
        focus_separation = R2 / tan(angle) + primary_at_secondary_rim;
    else
        focus_separation = R2 / tan(angle) - primary_at_secondary_rim;
    end
    output_focus_z = f1 - focus_separation;
else
    output_focus_z = in.feed_position_m;
    focus_separation = f1 - output_focus_z;
end
if ~isfinite(focus_separation) || focus_separation <= 0
    error('DualReflectorWizard:Geometry', ...
        'The selected feed definition does not produce separated construction foci.');
end

c = focus_separation / 2;
if strcmp(system_type, 'cassegrain')
    p = -(c^2 + (c - primary_at_secondary_rim)^2 + R2^2);
    q = c^2 * (c - primary_at_secondary_rim)^2;
    a2 = -p / 2 - nonnegative_sqrt(p^2 / 4 - q, 'Cassegrain a^2');
    a = nonnegative_sqrt(a2, 'Cassegrain a');
    b = nonnegative_sqrt(c^2 - a2, 'Cassegrain b');
    f2 = c - a;
    eccentricity = c / a;
    magnification_eccentricity = eccentricity;
    magnification = (focus_separation - f2) / f2;
    secondary_vertex_z = f1 - f2;
    secondary_rim_z = f1 - primary_at_secondary_rim;
    conic_type = 'hyperbola';
    profile_type = 'conic_surface';
    secondary_surface_sign = 1;
    active_side = 'convex_toward_feed';
else
    p = -(c^2 + (c + primary_at_secondary_rim)^2 + R2^2);
    q = c^2 * (c + primary_at_secondary_rim)^2;
    a2 = -p / 2 + nonnegative_sqrt(p^2 / 4 - q, 'Gregorian a^2');
    a = nonnegative_sqrt(a2, 'Gregorian a');
    b = nonnegative_sqrt(a2 - c^2, 'Gregorian b');
    f2 = a - c;
    eccentricity = c / a;
    magnification_eccentricity = a / c;
    magnification = (focus_separation + f2) / f2;
    secondary_vertex_z = f1 + f2;
    secondary_rim_z = f1 + primary_at_secondary_rim;
    conic_type = 'ellipse';
    profile_type = 'conic_surface';
    secondary_surface_sign = -1;
    active_side = 'concave_toward_feed';
end
if min([a, b, c, f2, magnification]) <= 0 || any(~isfinite([a, b, c, f2]))
    error('DualReflectorWizard:Geometry', 'The selected inputs do not produce a real secondary.');
end

secondary_center_z = (f1 + output_focus_z) / 2;
secondary_radius = b^2 / a;
secondary_sag = f2 - primary_at_secondary_rim;
feed_half_angle = atan2(R2, abs(secondary_rim_z - output_focus_z)) * 180 / pi;
primary_focus_to_rim = atan2(R1, primary_sag - f1) * 180 / pi;
feed_to_main_rim = atan2(R1, primary_sag - output_focus_z) * 180 / pi;
effective_focal_length = magnification * f1;
hole_radius = in.main_hole_diameter_m / 2;

wizard = struct();
wizard.primary = struct( ...
    'profile_type', 'conic_surface', 'conic_type', 'parabola', ...
    'physical_diameter_m', D1, 'physical_radius_m', R1, ...
    'hole_enabled', in.main_hole_enabled, ...
    'hole_diameter_m', in.main_hole_diameter_m, ...
    'hole_radius_m', hole_radius, 'focal_length_m', f1, ...
    'focal_ratio', f1 / D1, 'radius_of_curvature_m', 2 * f1, ...
    'conic_constant', -1, 'eccentricity', 1, ...
    'rim_sagitta_m', primary_sag, ...
    'vertex_rho_z_m', [0, 0], 'focus_rho_z_m', [0, f1], ...
    'inner_rim_rho_z_m', [hole_radius, conic_sag(hole_radius, 2*f1, -1)], ...
    'outer_rim_rho_z_m', [R1, primary_sag], ...
    'active_surface', 'concave_toward_secondary');
wizard.secondary = struct( ...
    'profile_type', profile_type, 'conic_type', conic_type, ...
    'physical_diameter_m', in.secondary_diameter_m, ...
    'physical_radius_m', R2, 'focal_length_from_vertex_m', f2, ...
    'radius_of_curvature_m', secondary_radius, ...
    'conic_constant', -eccentricity^2, 'eccentricity', eccentricity, ...
    'magnification_eccentricity', magnification_eccentricity, ...
    'magnification_conic_constant', -magnification_eccentricity^2, ...
    'semi_major_axis_m', a, 'semi_minor_axis_m', b, ...
    'linear_eccentricity_m', c, 'vertex_separation_m', 2*a, ...
    'focus_separation_m', 2*c, 'sagitta_to_rim_m', secondary_sag, ...
    'rim_to_tip_height_m', abs(secondary_sag), ...
    'primary_profile_height_at_rim_m', primary_at_secondary_rim, ...
    'center_rho_z_m', [0, secondary_center_z], ...
    'vertex_rho_z_m', [0, secondary_vertex_z], ...
    'outer_rim_rho_z_m', [R2, secondary_rim_z], ...
    'near_focus_rho_z_m', [0, f1], ...
    'far_focus_rho_z_m', [0, output_focus_z], ...
    'axis_direction_xyz', [0, 0, 1], 'axis_angle_to_global_z_deg', 0, ...
    'active_surface', active_side);
wizard.optical_points = struct( ...
    'primary_vertex_rho_z_m', [0, 0], ...
    'primary_focus_rho_z_m', [0, f1], ...
    'output_focus_rho_z_m', [0, output_focus_z], ...
    'geometric_feed_phase_center_rho_z_m', [0, output_focus_z], ...
    'secondary_center_rho_z_m', [0, secondary_center_z], ...
    'secondary_vertex_rho_z_m', [0, secondary_vertex_z], ...
    'secondary_rim_rho_z_m', [R2, secondary_rim_z]);
wizard.distances = struct( ...
    'primary_vertex_to_primary_focus_m', f1, ...
    'primary_vertex_to_output_focus_signed_m', output_focus_z, ...
    'primary_vertex_to_secondary_vertex_m', abs(secondary_vertex_z), ...
    'output_focus_to_secondary_vertex_m', abs(secondary_vertex_z-output_focus_z), ...
    'output_focus_to_secondary_rim_m', hypot(R2, secondary_rim_z-output_focus_z), ...
    'secondary_vertex_separation_m', 2*a, ...
    'secondary_focus_separation_m', 2*c);
wizard.angles = struct( ...
    'primary_focus_to_primary_rim_deg', primary_focus_to_rim, ...
    'feed_to_secondary_rim_deg', feed_half_angle, ...
    'feed_to_primary_rim_deg', feed_to_main_rim, ...
    'geometric_spillover_sector_deg', feed_to_main_rim-feed_half_angle);
wizard.optics = struct( ...
    'secondary_magnification', magnification, ...
    'eccentricity_magnification_parameter', ...
        (magnification_eccentricity+1)/(magnification_eccentricity-1), ...
    'effective_focal_length_m', effective_focal_length, ...
    'effective_focal_ratio', effective_focal_length/D1);

rho1 = linspace(hole_radius, R1, 301).';
rho2 = linspace(0, R2, 201).';
z2 = secondary_vertex_z + secondary_surface_sign .* ...
    conic_sag(rho2, secondary_radius, -eccentricity^2);
wizard.drawing = struct( ...
    'primary_meridian_rho_z_m', [rho1, conic_sag(rho1, 2*f1, -1)], ...
    'secondary_meridian_rho_z_m', [rho2, z2], ...
    'physical_ray_feed_secondary_primary', ...
        {[0, output_focus_z; R2, secondary_rim_z; R1, primary_sag]}, ...
    'focus_markers_rho_z_m', [0, output_focus_z; 0, f1], ...
    'vertex_markers_rho_z_m', [0, 0; 0, secondary_vertex_z]);

wizard.inputs.feed_position_m = output_focus_z;
wizard.inputs.feed_half_angle_deg = feed_half_angle;
end

function wizard = construct_ringfocus(in)
D = in.main_diameter_m;
R = D / 2;
r = in.secondary_diameter_m / 2;
f = in.main_focal_ratio * D;
if r >= R
    error('DualReflectorWizard:RingFocus', ...
        'Ring focus requires secondary_diameter_m < main_diameter_m.');
end
Rm = R-r;
zm = Rm^2/(4*f);

if strcmp(in.definition_mode, 'feed_position')
    L = in.feed_position_m;
    z1_raw = -L;
    denominator = 2*(z1_raw+f+f*r/Rm);
    if denominator <= 0
        error('DualReflectorWizard:RingFocus', ...
            'feed_position_m is incompatible with the ring-focus construction.');
    end
    v = 2*atan(r/denominator);
else
    v = in.feed_half_angle_deg*pi/180;
    z1_raw = (r/tan(v/2)-2*f*r/Rm)/2-f;
    L = -z1_raw;
end
if ~isfinite(L) || L <= 0 || v <= 0 || v >= pi/2
    error('DualReflectorWizard:RingFocus', 'The inputs do not produce a valid ring focus.');
end

z2_raw = z1_raw+zm;
z3_raw = z1_raw+f+(f-zm)*r/Rm;
z4_raw = r/tan(v);
z5_raw = 0;
z6_raw = z1_raw+f;
shift = -z1_raw;
P1 = [r, z1_raw+shift];
P2 = [R, z2_raw+shift];
P3 = [0, z3_raw+shift];
P4 = [r, z4_raw+shift];
P5 = [0, z5_raw+shift];
P6 = [r, z6_raw+shift];

ellipse_length = norm(P4-P5)+norm(P4-P6);
a = ellipse_length/2;
center = (P5+P6)/2;
c = norm(P6-P5)/2;
b = nonnegative_sqrt(a^2-c^2, 'ring-focus ellipse b');
eccentricity = c/a;
radius = b^2/a;
f2 = a-c;
major = (P6-P5)/norm(P6-P5);
minor = [-major(2), major(1)];
theta3 = ellipse_parameter(P3, center, major, minor, a, b);
theta4 = ellipse_parameter(P4, center, major, minor, a, b);
delta = atan2(sin(theta4-theta3), cos(theta4-theta3));
[sagitta_point, sagitta_theta, sagitta_is_interior] = ...
    highest_ellipse_point(center, major, minor, a, b, theta3, delta, P3, P4);

secondary_sag = sagitta_point(2)-P4(2);
secondary_sag_to_tip = sagitta_point(2)-P3(2);
secondary_rim_to_tip = abs(P4(2)-P3(2));
primary_focus_to_rim = atan2(Rm, P2(2)-P6(2))*180/pi;
feed_to_main_rim = atan2(R, P2(2)-P5(2))*180/pi;
feed_half_angle = v*180/pi;

wizard = struct();
wizard.primary = struct( ...
    'profile_type', 'revolved_conic_arc', 'conic_type', 'parabola', ...
    'physical_diameter_m', D, 'physical_radius_m', R, ...
    'hole_enabled', true, 'hole_diameter_m', 2*r, 'hole_radius_m', r, ...
    'focal_length_m', f, 'focal_ratio', f/D, ...
    'radius_of_curvature_m', 2*f, 'conic_constant', -1, ...
    'eccentricity', 1, 'rim_sagitta_m', zm, ...
    'vertex_rho_z_m', P1, 'focus_rho_z_m', P6, ...
    'inner_rim_rho_z_m', P1, 'outer_rim_rho_z_m', P2, ...
    'active_surface', 'concave_toward_secondary');
wizard.secondary = struct( ...
    'profile_type', 'revolved_conic_arc', 'conic_type', 'ellipse', ...
    'physical_diameter_m', 2*r, 'physical_radius_m', r, ...
    'focal_length_from_vertex_m', f2, 'radius_of_curvature_m', radius, ...
    'conic_constant', -eccentricity^2, 'eccentricity', eccentricity, ...
    'semi_major_axis_m', a, 'semi_minor_axis_m', b, ...
    'linear_eccentricity_m', c, 'vertex_separation_m', 2*a, ...
    'focus_separation_m', 2*c, 'sagitta_to_rim_m', secondary_sag, ...
    'sagitta_to_tip_height_m', secondary_sag_to_tip, ...
    'rim_to_tip_height_m', secondary_rim_to_tip, ...
    'center_rho_z_m', center, 'vertex_rho_z_m', P3, ...
    'tip_rho_z_m', P3, 'outer_rim_rho_z_m', P4, ...
    'near_focus_rho_z_m', P6, 'far_focus_rho_z_m', P5, ...
    'axis_direction_xyz', [major(1), 0, major(2)], ...
    'axis_angle_to_global_z_deg', acos(max(-1,min(1,major(2))))*180/pi, ...
    'active_surface', 'convex_toward_feed');
wizard.optical_points = struct( ...
    'primary_vertex_rho_z_m', P1, 'primary_focus_rho_z_m', P6, ...
    'output_focus_rho_z_m', P5, ...
    'geometric_feed_phase_center_rho_z_m', P5, ...
    'secondary_center_rho_z_m', center, ...
    'secondary_vertex_rho_z_m', P3, 'secondary_rim_rho_z_m', P4);
wizard.distances = struct( ...
    'primary_vertex_to_primary_focus_m', f, ...
    'primary_vertex_to_output_focus_signed_m', L, ...
    'primary_vertex_to_secondary_vertex_m', norm(P3-P1), ...
    'output_focus_to_secondary_tip_m', norm(P3-P5), ...
    'output_focus_to_secondary_rim_m', norm(P4-P5), ...
    'secondary_vertex_separation_m', 2*a, ...
    'secondary_focus_separation_m', 2*c);
wizard.angles = struct( ...
    'primary_focus_to_primary_rim_deg', primary_focus_to_rim, ...
    'feed_to_secondary_rim_deg', feed_half_angle, ...
    'feed_to_primary_rim_deg', feed_to_main_rim, ...
    'geometric_spillover_sector_deg', feed_to_main_rim-feed_half_angle);
wizard.optics = struct('overall_focal_ratio', f/D);

theta = theta3+linspace(0,delta,301).';
ellipse_curve = bsxfun(@plus, center, ...
    a*cos(theta)*major+b*sin(theta)*minor);
rho_main = linspace(r,R,301).';
z_main = (rho_main-r).^2/(4*f);
wizard.ring_focus = struct( ...
    'construction_points_rho_z_m', struct('P1',P1,'P2',P2,'P3',P3, ...
        'P4',P4,'P5',P5,'P6',P6), ...
    'annular_profile_width_m', Rm, ...
    'equivalent_parabola_diameter_m', 2*Rm, ...
    'equivalent_parabola_focal_ratio', f/(2*Rm), ...
    'overall_focal_ratio', f/D, ...
    'ellipse_center_rho_z_m', center, ...
    'ellipse_major_direction_rho_z', major, ...
    'ellipse_minor_direction_rho_z', minor, ...
    'ellipse_parameter_start_rad', theta3, ...
    'ellipse_parameter_delta_rad', delta, ...
    'secondary_sagitta_rho_z_m', sagitta_point, ...
    'secondary_sagitta_parameter_rad', sagitta_theta, ...
    'secondary_sagitta_is_inside_arc', sagitta_is_interior);
wizard.drawing = struct( ...
    'primary_meridian_rho_z_m', [rho_main,z_main], ...
    'secondary_meridian_rho_z_m', ellipse_curve, ...
    'physical_ray_feed_secondary_primary', {[P5;P4;P2]}, ...
    'focus_markers_rho_z_m', [P5;P6], ...
    'vertex_markers_rho_z_m', [P1;P3]);

wizard.inputs.feed_position_m = L;
wizard.inputs.feed_half_angle_deg = feed_half_angle;
wizard.inputs.main_hole_enabled = true;
wizard.inputs.main_hole_diameter_m = 2*r;
end

function in = normalize_inputs(system_type, raw)
if strcmp(system_type, 'ringfocus')
    defaults = struct('main_diameter_m',10,'main_focal_ratio',0.32, ...
        'secondary_diameter_m',1,'feed_position_m',[], ...
        'feed_half_angle_deg',55,'definition_mode','feed_half_angle', ...
        'main_hole_enabled',true,'main_hole_diameter_m',1);
else
    defaults = struct('main_diameter_m',10,'main_focal_ratio',0.35, ...
        'secondary_diameter_m',1,'feed_position_m',1, ...
        'feed_half_angle_deg',[],'definition_mode','feed_position', ...
        'main_hole_enabled',true,'main_hole_diameter_m',1);
end
in = struct();
in.main_diameter_m = input_value(raw, {'main_diameter_m','D1'}, defaults.main_diameter_m);
in.main_focal_ratio = input_value(raw, {'main_focal_ratio','f1_over_D1'}, defaults.main_focal_ratio);
in.secondary_diameter_m = input_value(raw, {'secondary_diameter_m','D2'}, defaults.secondary_diameter_m);
in.feed_position_m = input_value(raw, {'feed_position_m','focus_distance'}, defaults.feed_position_m);
in.feed_half_angle_deg = input_value(raw, {'feed_half_angle_deg','half_angle_deg'}, defaults.feed_half_angle_deg);
in.definition_mode = normalize_mode(input_value(raw, {'definition_mode','input_mode'}, defaults.definition_mode));
in.main_hole_enabled = logical_scalar(input_value(raw, {'main_hole_enabled','hole_in_main'}, defaults.main_hole_enabled), 'main_hole_enabled');
default_hole = in.secondary_diameter_m;
in.main_hole_diameter_m = input_value(raw, {'main_hole_diameter_m'}, default_hole);

positive_scalar(in.main_diameter_m, 'main_diameter_m');
positive_scalar(in.main_focal_ratio, 'main_focal_ratio');
positive_scalar(in.secondary_diameter_m, 'secondary_diameter_m');
if in.secondary_diameter_m >= in.main_diameter_m
    error('DualReflectorWizard:Inputs', ...
        'secondary_diameter_m must be smaller than main_diameter_m.');
end
if strcmp(in.definition_mode,'feed_position')
    finite_scalar(in.feed_position_m,'feed_position_m');
    if strcmp(system_type,'ringfocus') && in.feed_position_m <= 0
        error('DualReflectorWizard:Inputs','Ring-focus feed_position_m must be positive.');
    end
else
    positive_scalar(in.feed_half_angle_deg,'feed_half_angle_deg');
    if in.feed_half_angle_deg >= 90
        error('DualReflectorWizard:Inputs','feed_half_angle_deg must be below 90 degrees.');
    end
end
if strcmp(system_type,'ringfocus')
    in.main_hole_enabled = true;
    in.main_hole_diameter_m = in.secondary_diameter_m;
elseif in.main_hole_enabled
    positive_scalar(in.main_hole_diameter_m,'main_hole_diameter_m');
    if in.main_hole_diameter_m >= in.main_diameter_m
        error('DualReflectorWizard:Inputs','main_hole_diameter_m must be smaller than main_diameter_m.');
    end
else
    in.main_hole_diameter_m = 0;
end
end

function value = input_value(raw, names, fallback)
value = fallback;
for index = 1:numel(names)
    if isfield(raw,names{index}) && ~isempty(raw.(names{index}))
        value = raw.(names{index});
        return;
    end
end
end

function mode = normalize_mode(mode)
mode = lower(strtrim(char(mode)));
if any(strcmp(mode,{'feed_position','position','zwischenfokus','focus_distance'}))
    mode = 'feed_position';
elseif any(strcmp(mode,{'feed_half_angle','half_angle','halbwinkel'}))
    mode = 'feed_half_angle';
else
    error('DualReflectorWizard:Mode', ...
        'definition_mode must be feed_position or feed_half_angle.');
end
end

function type = normalize_system_type(type)
type = lower(strtrim(char(type)));
if strcmp(type,'kassegrain'), type='cassegrain'; end
if strcmp(type,'gregory'), type='gregorian'; end
if any(strcmp(type,{'ringfokus','ring focus','ring-focus'})), type='ringfocus'; end
if ~any(strcmp(type,{'cassegrain','gregorian','ringfocus'}))
    error('DualReflectorWizard:SystemType', ...
        'Use cassegrain, gregorian, or ringfocus.');
end
end

function result = validate_result(wizard)
values = [wizard.primary.physical_diameter_m, ...
    wizard.secondary.physical_diameter_m, ...
    wizard.primary.focal_length_m, ...
    wizard.angles.feed_to_secondary_rim_deg];
if any(~isfinite(values)) || any(values <= 0)
    error('DualReflectorWizard:Result', 'The constructed geometry is invalid.');
end
result = struct('status','valid','analytic_construction',true, ...
    'contains_source_model',false,'contains_power_results',false);
end

function z = conic_sag(rho,R,K)
root = 1-(1+K).*(rho./R).^2;
if any(root(:)<-1e-13)
    error('DualReflectorWizard:Conic','Requested radius lies outside the conic branch.');
end
root = max(root,0);
z = rho.^2./(R.*(1+sqrt(root)));
end

function theta = ellipse_parameter(point,center,major,minor,a,b)
delta = point-center;
theta = atan2(dot(delta,minor)/b,dot(delta,major)/a);
end

function [point,theta,is_inside] = highest_ellipse_point(center,major,minor,a,b,start,delta,P3,P4)
theta = atan2(b*minor(2),a*major(2));
relative = atan2(sin(theta-start),cos(theta-start));
tolerance = 1e-12;
if delta>=0
    is_inside = relative>=-tolerance && relative<=delta+tolerance;
else
    is_inside = relative<=tolerance && relative>=delta-tolerance;
end
if is_inside
    point = center+a*cos(theta)*major+b*sin(theta)*minor;
elseif P3(2)>=P4(2)
    point=P3; theta=start;
else
    point=P4; theta=start+delta;
end
end

function value = nonnegative_sqrt(value,label)
tolerance = 1e-12*max(1,abs(value));
if value < -tolerance
    error('DualReflectorWizard:Geometry','%s is negative.',label);
end
value = sqrt(max(value,0));
end

function value = positive_scalar(value,label)
finite_scalar(value,label);
if value<=0, error('DualReflectorWizard:Inputs','%s must be positive.',label); end
end

function value = finite_scalar(value,label)
if ~isnumeric(value) || ~isscalar(value) || ~isfinite(value)
    error('DualReflectorWizard:Inputs','%s must be a finite scalar.',label);
end
value=double(value);
end

function value = logical_scalar(value,label)
if ~(islogical(value)||isnumeric(value)) || ~isscalar(value) || ~isfinite(value)
    error('DualReflectorWizard:Inputs','%s must be a logical scalar.',label);
end
value=logical(value);
end
