function coordinate_system = CoordinateSystem(id, name, parent_id, translation_m, rotation_xyz_deg)
%COORDINATESYSTEM Define one node of a Cartesian coordinate-system tree.
%   The convention is p_parent = Rz*Ry*Rx*p_local + translation.

if nargin ~= 5
    error('CoordinateSystem:Arguments', ...
        'Expected id, name, parent_id, translation_m, and rotation_xyz_deg.');
end

coordinate_system = struct();
coordinate_system.id = text_scalar(id, 'id');
coordinate_system.name = text_scalar(name, 'name');
coordinate_system.parent_id = text_scalar(parent_id, 'parent_id', true);
coordinate_system.translation_m = row3(translation_m, 'translation_m');
coordinate_system.rotation_xyz_deg = row3(rotation_xyz_deg, 'rotation_xyz_deg');
end

function value = text_scalar(value, label, allow_empty)
if nargin < 3, allow_empty = false; end
if isstring(value) && isscalar(value), value = char(value); end
if ~ischar(value) || (~allow_empty && isempty(strtrim(value)))
    error('CoordinateSystem:Text', '%s must be a character vector.', label);
end
value = strtrim(value);
end

function value = row3(value, label)
if ~isnumeric(value) || numel(value) ~= 3 || any(~isfinite(value(:)))
    error('CoordinateSystem:Vector', '%s must contain three finite numbers.', label);
end
value = reshape(double(value), 1, 3);
end
