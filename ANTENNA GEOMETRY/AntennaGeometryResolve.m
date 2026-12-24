function resolved = AntennaGeometryResolve(geometry)
%ANTENNAGEOMETRYRESOLVE Resolve the coordinate-system tree to global space.

if nargin ~= 1 || ~isstruct(geometry) || ~isscalar(geometry)
    error('AntennaGeometryResolve:Arguments', 'Expected one geometry struct.');
end
coordinate_systems = as_cells(geometry.coordinate_systems);
count = numel(coordinate_systems);
state = zeros(1, count); % 0 unvisited, 1 visiting, 2 complete
rotations = cell(1, count);
translations = cell(1, count);

for index = 1:count
    resolve_one(index);
end

items = cell(1, count);
for index = 1:count
    items{index} = struct( ...
        'id', coordinate_systems{index}.id, ...
        'rotation_to_global', rotations{index}, ...
        'translation_to_global_m', translations{index});
end
resolved = struct('geometry_id', geometry.id, 'coordinate_systems', {items});

    function resolve_one(index)
        if state(index) == 2, return; end
        if state(index) == 1
            error('AntennaGeometryResolve:Cycle', ...
                'Coordinate-system hierarchy contains a cycle at %s.', ...
                coordinate_systems{index}.id);
        end
        state(index) = 1;
        local_rotation = xyz_rotation(coordinate_systems{index}.rotation_xyz_deg);
        local_translation = reshape(coordinate_systems{index}.translation_m, 3, 1);
        parent_id = coordinate_systems{index}.parent_id;
        if isempty(parent_id)
            rotations{index} = local_rotation;
            translations{index} = local_translation;
        else
            parent_index = find(strcmp(parent_id, item_ids(coordinate_systems)), 1);
            if isempty(parent_index)
                error('AntennaGeometryResolve:Parent', ...
                    'Unknown parent coordinate system: %s.', parent_id);
            end
            resolve_one(parent_index);
            rotations{index} = rotations{parent_index} * local_rotation;
            translations{index} = rotations{parent_index} * local_translation + ...
                translations{parent_index};
        end
        state(index) = 2;
    end
end

function rotation = xyz_rotation(rotation_xyz_deg)
angle = reshape(double(rotation_xyz_deg), 1, 3) * pi / 180;
cx = cos(angle(1)); sx = sin(angle(1));
cy = cos(angle(2)); sy = sin(angle(2));
cz = cos(angle(3)); sz = sin(angle(3));
rx = [1, 0, 0; 0, cx, -sx; 0, sx, cx];
ry = [cy, 0, sy; 0, 1, 0; -sy, 0, cy];
rz = [cz, -sz, 0; sz, cz, 0; 0, 0, 1];
rotation = rz * ry * rx;
end

function items = as_cells(items)
if isempty(items), items = {}; elseif isstruct(items), items = num2cell(items); end
end

function ids = item_ids(items)
ids = cell(1, numel(items));
for index = 1:numel(items), ids{index} = items{index}.id; end
end
