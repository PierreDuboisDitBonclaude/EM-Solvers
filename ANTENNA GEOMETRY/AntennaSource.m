function source = AntennaSource(id, name, coordinate_system_id, phase_center_local_m, axis_local)
%ANTENNASOURCE Define only the geometric part of an antenna source.

if nargin ~= 5
    error('AntennaSource:Arguments', ...
        'Expected id, name, coordinate_system_id, phase center, and axis.');
end

source = struct();
source.id = required_text(id, 'id');
source.name = required_text(name, 'name');
source.coordinate_system_id = required_text(coordinate_system_id, 'coordinate_system_id');
source.phase_center_local_m = row3(phase_center_local_m, 'phase_center_local_m');
source.axis_local = unit_row3(axis_local, 'axis_local');
end

function value = required_text(value, label)
if isstring(value) && isscalar(value), value = char(value); end
if ~ischar(value) || isempty(strtrim(value))
    error('AntennaSource:Text', '%s must be nonempty text.', label);
end
value = strtrim(value);
end

function value = row3(value, label)
if ~isnumeric(value) || numel(value) ~= 3 || any(~isfinite(value(:)))
    error('AntennaSource:Vector', '%s must contain three finite numbers.', label);
end
value = reshape(double(value), 1, 3);
end

function value = unit_row3(value, label)
value = row3(value, label);
length_value = norm(value);
if length_value <= eps
    error('AntennaSource:Axis', '%s must be nonzero.', label);
end
value = value / length_value;
end
