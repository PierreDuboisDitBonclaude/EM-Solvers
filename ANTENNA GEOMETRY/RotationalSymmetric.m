function reflector = RotationalSymmetric(specification)
%ROTATIONALSYMMETRIC Create a compact analytic rotational reflector.
%   Supported profiles are conic_surface, revolved_conic_arc, polynomial,
%   zernike_m0, and plane. The profile and rim are independent definitions
%   in the same local coordinate system.

if nargin ~= 1 || ~isstruct(specification) || ~isscalar(specification)
    error('RotationalSymmetric:Specification', 'The input must be one scalar struct.');
end

reflector = struct();
reflector.id = required_text(required_field(specification, 'id'), 'id');
reflector.name = required_text(required_field(specification, 'name'), 'name');
reflector.kind = 'rotational_symmetric';
reflector.coordinate_system_id = required_text( ...
    required_field(specification, 'coordinate_system_id'), 'coordinate_system_id');
reflector.profile = validate_profile(required_field(specification, 'profile'));
reflector.rim = validate_rim(required_field(specification, 'rim'));
reflector.reference = validate_reference(required_field(specification, 'reference'), ...
    reflector.profile, reflector.rim);
reflector.orientation = validate_orientation(required_field(specification, 'orientation'));

% Evaluate the reference once so invalid profile/rim combinations fail early.
RotationalSymmetricEvaluate(reflector, representative_radius(reflector.rim));
end

function profile = validate_profile(profile)
if ~isstruct(profile) || ~isscalar(profile)
    error('RotationalSymmetric:Profile', 'profile must be one scalar struct.');
end
profile.kind = lower(required_text(required_field(profile, 'kind'), 'profile.kind'));
switch profile.kind
    case 'conic_surface'
        profile.conic_type = lower(required_text(required_field(profile, 'conic_type'), ...
            'profile.conic_type'));
        allowed = {'sphere', 'ellipse', 'parabola', 'hyperbola'};
        require_member(profile.conic_type, allowed, 'profile.conic_type');
        profile.radius_of_curvature_m = positive_scalar( ...
            required_field(profile, 'radius_of_curvature_m'), ...
            'profile.radius_of_curvature_m');
        profile.conic_constant = finite_scalar( ...
            required_field(profile, 'conic_constant'), 'profile.conic_constant');
        validate_conic_name(profile.conic_type, profile.conic_constant);
        profile.branch = optional_text(profile, 'branch', 'vertex_branch');
    case 'revolved_conic_arc'
        profile.conic_type = lower(required_text(required_field(profile, 'conic_type'), ...
            'profile.conic_type'));
        require_member(profile.conic_type, {'ellipse', 'hyperbola', 'parabola'}, ...
            'profile.conic_type');
        profile.center_rho_z_m = row2(required_field(profile, 'center_rho_z_m'), ...
            'profile.center_rho_z_m');
        profile.rotation_deg = finite_scalar(optional_field(profile, ...
            'rotation_deg', 0), 'profile.rotation_deg');
        profile.parameter_start = finite_scalar(required_field(profile, ...
            'parameter_start'), 'profile.parameter_start');
        profile.parameter_end = finite_scalar(required_field(profile, ...
            'parameter_end'), 'profile.parameter_end');
        if profile.parameter_start == profile.parameter_end
            error('RotationalSymmetric:Arc', 'The arc parameter interval must be nonzero.');
        end
        switch profile.conic_type
            case 'ellipse'
                profile.semi_axes_m = row2_positive( ...
                    required_field(profile, 'semi_axes_m'), 'profile.semi_axes_m');
            case 'hyperbola'
                profile.semi_axes_m = row2_positive( ...
                    required_field(profile, 'semi_axes_m'), 'profile.semi_axes_m');
                profile.branch_sign = finite_scalar(optional_field(profile, ...
                    'branch_sign', 1), 'profile.branch_sign');
                if ~ismember(profile.branch_sign, [-1, 1])
                    error('RotationalSymmetric:Arc', 'branch_sign must be +1 or -1.');
                end
            case 'parabola'
                profile.focal_length_m = positive_scalar( ...
                    required_field(profile, 'focal_length_m'), 'profile.focal_length_m');
        end
        validate_arc_monotonicity(profile);
    case 'polynomial'
        profile.normalization_radius_m = positive_scalar( ...
            required_field(profile, 'normalization_radius_m'), ...
            'profile.normalization_radius_m');
        profile.coefficients_m = finite_row(required_field(profile, ...
            'coefficients_m'), 'profile.coefficients_m');
    case 'zernike_m0'
        profile.normalization_radius_m = positive_scalar( ...
            required_field(profile, 'normalization_radius_m'), ...
            'profile.normalization_radius_m');
        profile.radial_orders = finite_row(required_field(profile, ...
            'radial_orders'), 'profile.radial_orders');
        profile.mode_amplitudes_m = finite_row(required_field(profile, ...
            'mode_amplitudes_m'), 'profile.mode_amplitudes_m');
        if numel(profile.radial_orders) ~= numel(profile.mode_amplitudes_m)
            error('RotationalSymmetric:Zernike', ...
                'radial_orders and mode_amplitudes_m must have the same length.');
        end
        if any(profile.radial_orders < 0) || any(profile.radial_orders ~= round(profile.radial_orders)) || ...
                any(mod(profile.radial_orders, 2) ~= 0)
            error('RotationalSymmetric:Zernike', ...
                'For m=0, radial_orders must contain nonnegative even integers.');
        end
        profile.azimuthal_order = 0;
        profile.basis_normalization = 'Rnm_at_unit_radius_equals_1';
    case 'plane'
        profile.offset_m = finite_scalar(optional_field(profile, 'offset_m', 0), ...
            'profile.offset_m');
    otherwise
        error('RotationalSymmetric:ProfileKind', 'Unsupported profile kind: %s.', profile.kind);
end
end

function rim = validate_rim(rim)
if ~isstruct(rim) || ~isscalar(rim)
    error('RotationalSymmetric:Rim', 'rim must be one scalar struct.');
end
outer = required_field(rim, 'outer');
if ~isstruct(outer) || ~isscalar(outer)
    error('RotationalSymmetric:Rim', 'rim.outer must be one scalar struct.');
end
outer.kind = lower(required_text(required_field(outer, 'kind'), 'rim.outer.kind'));
require_member(outer.kind, {'circle', 'ellipse'}, 'rim.outer.kind');
outer.center_xy_m = row2(optional_field(outer, 'center_xy_m', [0, 0]), ...
    'rim.outer.center_xy_m');
if strcmp(outer.kind, 'circle')
    if isfield(outer, 'radius_m')
        radius = positive_scalar(outer.radius_m, 'rim.outer.radius_m');
    elseif isfield(outer, 'semi_axes_m')
        axes_values = row2_positive(outer.semi_axes_m, 'rim.outer.semi_axes_m');
        if abs(axes_values(1) - axes_values(2)) > ...
                100 * eps(max(axes_values))
            error('RotationalSymmetric:Rim', ...
                'A circular rim must have equal semi axes.');
        end
        radius = axes_values(1);
    else
        error('RotationalSymmetric:MissingField', ...
            'A circular outer rim requires radius_m or semi_axes_m.');
    end
    outer.semi_axes_m = [radius, radius];
    outer.rotation_deg = 0;
    if isfield(outer, 'radius_m'), outer = rmfield(outer, 'radius_m'); end
else
    outer.semi_axes_m = row2_positive(required_field(outer, 'semi_axes_m'), ...
        'rim.outer.semi_axes_m');
    outer.rotation_deg = finite_scalar(optional_field(outer, 'rotation_deg', 0), ...
        'rim.outer.rotation_deg');
end

inner = optional_field(rim, 'inner', struct('kind', 'none'));
if ~isstruct(inner) || ~isscalar(inner)
    error('RotationalSymmetric:Rim', 'rim.inner must be one scalar struct.');
end
inner.kind = lower(required_text(required_field(inner, 'kind'), 'rim.inner.kind'));
require_member(inner.kind, {'none', 'circle'}, 'rim.inner.kind');
if strcmp(inner.kind, 'circle')
    inner.center_xy_m = row2(optional_field(inner, 'center_xy_m', [0, 0]), ...
        'rim.inner.center_xy_m');
    inner.radius_m = positive_scalar(required_field(inner, 'radius_m'), ...
        'rim.inner.radius_m');
    if norm(inner.center_xy_m) > 100 * eps(max(1, inner.radius_m))
        error('RotationalSymmetric:Rim', ...
            'The initial geometry format permits only a centered circular inner rim.');
    end
else
    inner = struct('kind', 'none');
end
rim = struct('outer', outer, 'inner', inner);
validate_inner_inside_outer(rim);
end

function reference = validate_reference(reference, profile, rim)
if ~isstruct(reference) || ~isscalar(reference)
    error('RotationalSymmetric:Reference', 'reference must be one scalar struct.');
end
reference.mode = lower(required_text(required_field(reference, 'mode'), 'reference.mode'));
allowed = {'vertex', 'inner_rim', 'outer_rim', 'focus_near', 'focus_far'};
require_member(reference.mode, allowed, 'reference.mode');
if strcmp(reference.mode, 'inner_rim') && ~strcmp(rim.inner.kind, 'circle')
    error('RotationalSymmetric:Reference', ...
        'inner_rim requires a centered circular inner rim.');
end
if strcmp(reference.mode, 'outer_rim') && ...
        (~strcmp(rim.outer.kind, 'circle') || norm(rim.outer.center_xy_m) > 100 * eps)
    error('RotationalSymmetric:Reference', ...
        'outer_rim requires a centered circular outer rim.');
end
if any(strcmp(reference.mode, {'focus_near', 'focus_far'})) && ...
        ~strcmp(profile.kind, 'conic_surface')
    error('RotationalSymmetric:Reference', ...
        'Focus references currently require a true conic_surface with an axial focus.');
end
if strcmp(reference.mode, 'focus_far') && strcmp(profile.conic_type, 'parabola')
    error('RotationalSymmetric:Reference', 'A parabola has no finite far focus.');
end
end

function orientation = validate_orientation(orientation)
if ~isstruct(orientation) || ~isscalar(orientation)
    error('RotationalSymmetric:Orientation', 'orientation must be one scalar struct.');
end
orientation.surface_1_normal_sign = finite_scalar( ...
    required_field(orientation, 'surface_1_normal_sign'), ...
    'orientation.surface_1_normal_sign');
orientation.active_surface = finite_scalar(required_field(orientation, ...
    'active_surface'), 'orientation.active_surface');
if ~ismember(orientation.surface_1_normal_sign, [-1, 1])
    error('RotationalSymmetric:Orientation', 'surface_1_normal_sign must be +1 or -1.');
end
if ~ismember(orientation.active_surface, [1, 2])
    error('RotationalSymmetric:Orientation', 'active_surface must be 1 or 2.');
end
end

function validate_conic_name(name, conic_constant)
tolerance = 1e-10;
switch name
    case 'sphere'
        valid = abs(conic_constant) <= tolerance;
    case 'ellipse'
        valid = conic_constant > -1 + tolerance && conic_constant < -tolerance;
    case 'parabola'
        valid = abs(conic_constant + 1) <= tolerance;
    case 'hyperbola'
        valid = conic_constant < -1 - tolerance;
end
if ~valid
    error('RotationalSymmetric:Conic', ...
        'conic_type %s is inconsistent with conic_constant %.16g.', ...
        name, conic_constant);
end
end

function validate_arc_monotonicity(profile)
t = linspace(profile.parameter_start, profile.parameter_end, 257);
[rho, ~, drho, ~] = arc_coordinates(profile, t);
scale = max(1, max(abs(rho)));
if any(abs(drho) <= 1e-12 * scale) || ...
        ~(all(diff(rho) > 0) || all(diff(rho) < 0))
    error('RotationalSymmetric:Arc', ...
        'The selected revolved conic arc must be single-valued z(rho).');
end
end

function [rho, z, drho, dz] = arc_coordinates(profile, parameter)
alpha = profile.rotation_deg * pi / 180;
ca = cos(alpha); sa = sin(alpha);
center = profile.center_rho_z_m;
switch profile.conic_type
    case 'ellipse'
        a = profile.semi_axes_m(1); b = profile.semi_axes_m(2);
        u = a * cos(parameter); v = b * sin(parameter);
        du = -a * sin(parameter); dv = b * cos(parameter);
    case 'hyperbola'
        a = profile.semi_axes_m(1); b = profile.semi_axes_m(2);
        branch = profile.branch_sign;
        u = branch * a * cosh(parameter); v = b * sinh(parameter);
        du = branch * a * sinh(parameter); dv = b * cosh(parameter);
    case 'parabola'
        f = profile.focal_length_m;
        u = 2 * f * parameter; v = f * parameter.^2;
        du = 2 * f * ones(size(parameter)); dv = 2 * f * parameter;
end
rho = center(1) + ca * u - sa * v;
z = center(2) + sa * u + ca * v;
drho = ca * du - sa * dv;
dz = sa * du + ca * dv;
end

function validate_inner_inside_outer(rim)
if strcmp(rim.inner.kind, 'none'), return; end
phi = linspace(0, 2*pi, 361);
xy = rim.inner.radius_m * [cos(phi); sin(phi)];
centered = xy - rim.outer.center_xy_m(:);
angle = -rim.outer.rotation_deg * pi / 180;
rotation = [cos(angle), -sin(angle); sin(angle), cos(angle)];
ellipse_xy = rotation * centered;
inside_value = (ellipse_xy(1,:) / rim.outer.semi_axes_m(1)).^2 + ...
    (ellipse_xy(2,:) / rim.outer.semi_axes_m(2)).^2;
if any(inside_value >= 1 - 1e-12)
    error('RotationalSymmetric:Rim', 'The inner rim must lie strictly inside the outer rim.');
end
end

function value = representative_radius(rim)
value = max(rim.outer.semi_axes_m);
end

function value = required_field(structure, name)
if ~isfield(structure, name)
    error('RotationalSymmetric:MissingField', 'Missing required field: %s.', name);
end
value = structure.(name);
end

function value = optional_field(structure, name, default_value)
if isfield(structure, name), value = structure.(name); else, value = default_value; end
end

function value = required_text(value, label)
if isstring(value) && isscalar(value), value = char(value); end
if ~ischar(value) || isempty(strtrim(value))
    error('RotationalSymmetric:Text', '%s must be nonempty text.', label);
end
value = strtrim(value);
end

function value = optional_text(structure, name, default_value)
value = required_text(optional_field(structure, name, default_value), name);
end

function require_member(value, allowed, label)
if ~any(strcmp(value, allowed))
    error('RotationalSymmetric:Value', '%s has unsupported value %s.', label, value);
end
end

function value = finite_scalar(value, label)
if ~isnumeric(value) || ~isscalar(value) || ~isfinite(value)
    error('RotationalSymmetric:Number', '%s must be one finite number.', label);
end
value = double(value);
end

function value = positive_scalar(value, label)
value = finite_scalar(value, label);
if value <= 0, error('RotationalSymmetric:Number', '%s must be positive.', label); end
end

function value = row2(value, label)
if ~isnumeric(value) || numel(value) ~= 2 || any(~isfinite(value(:)))
    error('RotationalSymmetric:Vector', '%s must contain two finite numbers.', label);
end
value = reshape(double(value), 1, 2);
end

function value = row2_positive(value, label)
value = row2(value, label);
if any(value <= 0), error('RotationalSymmetric:Vector', '%s must be positive.', label); end
end

function value = finite_row(value, label)
if ~isnumeric(value) || isempty(value) || any(~isfinite(value(:)))
    error('RotationalSymmetric:Vector', '%s must contain finite numbers.', label);
end
value = reshape(double(value), 1, []);
end
