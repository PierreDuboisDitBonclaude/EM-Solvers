function far_field = FarFieldGeometry(id, name, coordinate_system_id, phase_origin_local_m, boresight_local, basis_x_local)
%FARFIELDGEOMETRY Define far-field orientation without a sampling grid.

if nargin ~= 6
    error('FarFieldGeometry:Arguments', ...
        'Expected id, name, coordinate-system id, phase origin, boresight, and basis x.');
end

far_field = struct();
far_field.id = required_text(id, 'id');
far_field.name = required_text(name, 'name');
far_field.coordinate_system_id = required_text(coordinate_system_id, 'coordinate_system_id');
far_field.phase_origin_local_m = row3(phase_origin_local_m, 'phase_origin_local_m');
far_field.boresight_local = unit_row3(boresight_local, 'boresight_local');
basis_x = row3(basis_x_local, 'basis_x_local');
basis_x = basis_x - dot(basis_x, far_field.boresight_local) * far_field.boresight_local;
if norm(basis_x) <= 100 * eps
    error('FarFieldGeometry:Basis', 'basis_x_local must not be parallel to boresight_local.');
end
far_field.basis_x_local = basis_x / norm(basis_x);
far_field.basis_y_local = cross(far_field.boresight_local, far_field.basis_x_local);
end

function value = required_text(value, label)
if isstring(value) && isscalar(value), value = char(value); end
if ~ischar(value) || isempty(strtrim(value))
    error('FarFieldGeometry:Text', '%s must be nonempty text.', label);
end
value = strtrim(value);
end

function value = row3(value, label)
if ~isnumeric(value) || numel(value) ~= 3 || any(~isfinite(value(:)))
    error('FarFieldGeometry:Vector', '%s must contain three finite numbers.', label);
end
value = reshape(double(value), 1, 3);
end

function value = unit_row3(value, label)
value = row3(value, label);
length_value = norm(value);
if length_value <= eps
    error('FarFieldGeometry:Axis', '%s must be nonzero.', label);
end
value = value / length_value;
end
