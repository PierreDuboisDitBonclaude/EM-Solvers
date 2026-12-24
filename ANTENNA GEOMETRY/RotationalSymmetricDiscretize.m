% Modified for standalone use: square-root ring rule renamed to sqrt_ring.
function surface = RotationalSymmetricDiscretize(geometry, reflector_id, discretization)
%ROTATIONALSYMMETRICDISCRETIZE Generate quadrature points for one reflector.
%   Radial chart integration uses Gauss-Legendre; periodic azimuthal
%   integration uses the trapezoidal rule. The analytic surface Jacobian
%   converts chart weights to physical surface-area weights.

if nargin ~= 3
    error('RotationalSymmetricDiscretize:Arguments', ...
        'Expected geometry, reflector id, and discretization specification.');
end
reflectors = as_cells(geometry.reflectors);
reflector_index = find(strcmp(reflector_id, item_ids(reflectors)), 1);
if isempty(reflector_index)
    error('RotationalSymmetricDiscretize:Reflector', ...
        'Unknown reflector id: %s.', reflector_id);
end
reflector = reflectors{reflector_index};

radial_count = required_positive_integer(discretization, 'radial_count', 2);
azimuth_reference = azimuth_reference_count(discretization);
azimuth_rule = normalized_azimuth_rule(discretization);
[q_nodes, q_weights] = GaussLegendreHighOrder(radial_count, 0, 1);
azimuth_count_per_ring = ring_azimuth_counts( ...
    reflector, q_nodes, azimuth_reference, azimuth_rule, discretization);

% A block always uses the complete quadrature rule, never a smaller Gauss rule.
if isfield(discretization,'plan_only') && discretization.plan_only
    surface=struct('reflector_id',reflector.id,'coordinate_system_id',reflector.coordinate_system_id, ...
        'radial_count',radial_count,'azimuth_count_per_ring',azimuth_count_per_ring, ...
        'point_count',sum(azimuth_count_per_ring));
    return;
end
radial_indices=1:radial_count;
if isfield(discretization,'radial_indices')
    radial_indices=discretization.radial_indices(:).';
    assert(all(radial_indices>=1 & radial_indices<=radial_count & radial_indices==fix(radial_indices)), ...
        'Invalid global radial indices.');
end

point_cells = cell(radial_count, 1);
normal_cells = cell(radial_count, 1);
weight_cells = cell(radial_count, 1);
rho_cells = cell(radial_count, 1);
phi_cells = cell(radial_count, 1);
radial_index_cells = cell(radial_count, 1);
azimuth_index_cells = cell(radial_count, 1);
normal_sign = reflector.orientation.surface_1_normal_sign;
if reflector.orientation.active_surface == 2, normal_sign = -normal_sign; end

for radial_index = radial_indices
    count = azimuth_count_per_ring(radial_index);
    phi = (0:count - 1).' .* (2 .* pi ./ count);
    q = q_nodes(radial_index);
    [outer_xy, outer_phi] = rim_curve(reflector.rim.outer, phi);
    [inner_xy, inner_phi] = inner_rim_curve(reflector, phi);
    xy = (1 - q) .* inner_xy + q .* outer_xy;
    dxy_dq = outer_xy - inner_xy;
    dxy_dphi = (1 - q) .* inner_phi + q .* outer_phi;
    x = xy(:,:,1); y = xy(:,:,2);
    rho = sqrt(x.^2 + y.^2);
    [z, dz_drho] = RotationalSymmetricEvaluate(reflector, rho);

    safe_rho = max(rho, realmin);
    drho_dq = (x .* dxy_dq(:,:,1) + y .* dxy_dq(:,:,2)) ./ safe_rho;
    drho_dphi = (x .* dxy_dphi(:,:,1) + y .* dxy_dphi(:,:,2)) ./ safe_rho;
    drho_dq(rho == 0) = 0;
    drho_dphi(rho == 0) = 0;
    tangent_q = cat(3, dxy_dq(:,:,1), dxy_dq(:,:,2), dz_drho .* drho_dq);
    tangent_phi = cat(3, dxy_dphi(:,:,1), dxy_dphi(:,:,2), dz_drho .* drho_dphi);
    normal_area = row_cross(tangent_q, tangent_phi);
    jacobian = sqrt(sum(normal_area.^2, 3));
    if any(~isfinite(jacobian(:))) || any(jacobian(:) <= 0)
        error('RotationalSymmetricDiscretize:Jacobian', ...
            'The rim mapping produced a singular or invalid surface Jacobian.');
    end
    normal_local = normal_sign .* normal_area ./ jacobian;
    point_cells{radial_index} = [x(:), y(:), z(:)];
    normal_cells{radial_index} = reshape(normal_local, [], 3);
    weight_cells{radial_index} = q_weights(radial_index) .* ...
        (2 .* pi ./ count) .* jacobian(:);
    rho_cells{radial_index} = rho(:);
    phi_cells{radial_index} = phi(:);
    radial_index_cells{radial_index} = radial_index .* ones(count, 1);
    azimuth_index_cells{radial_index} = (1:count).';
end

points_local = vertcat(point_cells{:});
normals_local = vertcat(normal_cells{:});
weights_m2 = vertcat(weight_cells{:});
rho = vertcat(rho_cells{:});
phi = vertcat(phi_cells{:});
resolved = AntennaGeometryResolve(geometry);
transform = find_transform(resolved.coordinate_systems, reflector.coordinate_system_id);
rotation = transform.rotation_to_global;
translation = reshape(transform.translation_to_global_m, 1, 3);
points_global = (rotation * points_local.').'+ translation;
normals_global = (rotation * normals_local.').';

surface = struct();
surface.reflector_id = reflector.id;
surface.coordinate_system_id = reflector.coordinate_system_id;
surface.radial_count = radial_count;
surface.azimuth_count = azimuth_reference;
surface.azimuth_reference = azimuth_reference;
surface.azimuth_rule = azimuth_rule;
surface.azimuth_count_per_ring = azimuth_count_per_ring;
surface.point_count = size(points_local, 1);
surface.points_local_m = points_local;
surface.points_global_m = points_global;
surface.normals_local = normals_local;
surface.normals_global = normals_global;
surface.weights_m2 = weights_m2(:);
surface.rho_m = rho;
surface.phi_rad = phi;
surface.radial_index = vertcat(radial_index_cells{:});
surface.azimuth_index = vertcat(azimuth_index_cells{:});
surface.total_area_m2 = sum(surface.weights_m2);
end

function count = azimuth_reference_count(discretization)
if isfield(discretization, 'azimuth_reference') && ...
        ~isempty(discretization.azimuth_reference)
    temporary = struct('value', discretization.azimuth_reference);
    count = required_positive_integer(temporary, 'value', 3);
else
    count = required_positive_integer(discretization, 'azimuth_count', 3);
end
end

function rule = normalized_azimuth_rule(discretization)
rule = 'sqrt_ring';
if isfield(discretization, 'azimuth_rule') && ...
        ~isempty(discretization.azimuth_rule)
    rule = lower(strtrim(char(discretization.azimuth_rule)));
end
if any(strcmp(rule, {'sqrt_azimuth_rule', 'sqrt'}))
    rule = 'sqrt_ring';
elseif any(strcmp(rule, {'constant', 'constant_phi'}))
    rule = 'constant';
elseif ~any(strcmp(rule, {'sqrt_ring', 'legacy_equal_area'}))
    error('RotationalSymmetricDiscretize:AzimuthRule', ...
        'Unknown azimuth rule: %s.', rule);
end
end

function counts = ring_azimuth_counts( ...
        reflector, q_nodes, reference_count, rule, discretization)
if strcmp(rule, 'constant')
    counts = reference_count .* ones(size(q_nodes));
    return;
end
if strcmp(rule, 'legacy_equal_area')
    center_segments = 4;
    if isfield(discretization, 'azimuth_center_segments') && ...
            ~isempty(discretization.azimuth_center_segments)
        temporary = struct('value', discretization.azimuth_center_segments);
        center_segments = required_positive_integer(temporary, 'value', 1);
    end
    counts = center_segments .* (2 .* (1:numel(q_nodes)).' - 1);
    return;
end

inner_radius = inner_characteristic_radius(reflector.rim.inner, ...
    reflector.rim.outer.center_xy_m);
outer_radius = rim_characteristic_radius(reflector.rim.outer);
ring_radius = (1 - q_nodes(:)) .* inner_radius + q_nodes(:) .* outer_radius;
normalized_radius = max(0, min(1, ring_radius ./ outer_radius));
counts = floor((max(reference_count, 10) - 10) .* ...
    sqrt(normalized_radius) + 0.5) + 10;
end

function radius = inner_characteristic_radius(definition, outer_center)
if strcmp(definition.kind, 'none')
    radius = norm(double(outer_center(:)));
else
    radius = norm(double(definition.center_xy_m(:))) + ...
        double(definition.radius_m);
end
end

function radius = rim_characteristic_radius(definition)
radius = norm(double(definition.center_xy_m(:))) + ...
    max(double(definition.semi_axes_m(:)));
if ~isfinite(radius) || radius <= 0
    error('RotationalSymmetricDiscretize:Rim', ...
        'The outer rim needs a positive characteristic radius.');
end
end

function [xy, derivative] = inner_rim_curve(reflector, phi)
if strcmp(reflector.rim.inner.kind, 'none')
    shape = size(phi);
    center = reshape(reflector.rim.outer.center_xy_m, 1, 1, 2);
    xy = repmat(center, shape(1), shape(2), 1);
    derivative = zeros(size(xy));
else
    definition = struct('kind', 'circle', ...
        'center_xy_m', reflector.rim.inner.center_xy_m, ...
        'semi_axes_m', [reflector.rim.inner.radius_m, ...
            reflector.rim.inner.radius_m], 'rotation_deg', 0);
    [xy, derivative] = rim_curve(definition, phi);
end
end

function [xy, derivative] = rim_curve(definition, phi)
center = reshape(definition.center_xy_m, 1, 1, 2);
axes_values = definition.semi_axes_m;
angle = definition.rotation_deg * pi / 180;
rotation = [cos(angle), -sin(angle); sin(angle), cos(angle)];
base = [axes_values(1) .* cos(phi(:)).'; axes_values(2) .* sin(phi(:)).'];
base_derivative = [-axes_values(1) .* sin(phi(:)).'; ...
    axes_values(2) .* cos(phi(:)).'];
rotated = rotation * base;
rotated_derivative = rotation * base_derivative;
shape = size(phi);
xy = cat(3, reshape(rotated(1,:), shape), reshape(rotated(2,:), shape)) + center;
derivative = cat(3, reshape(rotated_derivative(1,:), shape), ...
    reshape(rotated_derivative(2,:), shape));
end

function result = row_cross(a, b)
result = cat(3, ...
    a(:,:,2) .* b(:,:,3) - a(:,:,3) .* b(:,:,2), ...
    a(:,:,3) .* b(:,:,1) - a(:,:,1) .* b(:,:,3), ...
    a(:,:,1) .* b(:,:,2) - a(:,:,2) .* b(:,:,1));
end

function transform = find_transform(transforms, id)
for index = 1:numel(transforms)
    if strcmp(transforms{index}.id, id)
        transform = transforms{index};
        return;
    end
end
error('RotationalSymmetricDiscretize:CoordinateSystem', ...
    'No resolved transform found for %s.', id);
end

function count = required_positive_integer(structure, field_name, minimum)
if ~isfield(structure, field_name)
    error('RotationalSymmetricDiscretize:MissingField', ...
        'Missing discretization field %s.', field_name);
end
count = structure.(field_name);
if ~isnumeric(count) || ~isscalar(count) || ~isfinite(count) || ...
        count ~= round(count) || count < minimum
    error('RotationalSymmetricDiscretize:Count', ...
        '%s must be an integer >= %d.', field_name, minimum);
end
count = double(count);
end

function items = as_cells(items)
if isempty(items), items = {}; elseif isstruct(items), items = num2cell(items); end
end

function ids = item_ids(items)
ids = cell(1, numel(items));
for index = 1:numel(items), ids{index} = items{index}.id; end
end
