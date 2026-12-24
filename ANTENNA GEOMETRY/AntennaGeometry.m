% Modified for standalone use: square-root ring rule renamed to sqrt_ring.
function geometry = AntennaGeometry(action, varargin)
%ANTENNAGEOMETRY Create, extend, and validate a saved antenna geometry.
%   Geometry files contain definitions, not generated surface samples.

if isstring(action) && isscalar(action), action = char(action); end
if ~ischar(action)
    error('AntennaGeometry:Action', 'action must be text.');
end
action = lower(strtrim(action));

switch action
    case 'new'
        if numel(varargin) ~= 2
            error('AntennaGeometry:New', 'new expects geometry id and name.');
        end
        geometry = struct();
        geometry.format = 'antenna_geometry';
        geometry.schema_version = '1.0.0';
        geometry.id = required_text(varargin{1}, 'geometry id');
        geometry.name = required_text(varargin{2}, 'geometry name');
        geometry.units = 'SI';
        geometry.coordinate_systems = {};
        geometry.reflectors = {};
        geometry.panel_sets = {};
        geometry.strut_sets = {};
        geometry.sources = {};
        geometry.far_fields = {};
        geometry.discretizations = {};
    case {'add_coordinate_system', 'add_reflector', 'add_source', ...
            'add_far_field', 'add_discretization','add_panel_set','add_strut_set'}
        if numel(varargin) ~= 2
            error('AntennaGeometry:Add', '%s expects geometry and one item.', action);
        end
        geometry = varargin{1};
        item = varargin{2};
        field_name = action_to_field(action);
        geometry = normalize_lists(geometry);
        if ~isstruct(item) || ~isscalar(item)
            error('AntennaGeometry:Add', 'The item must be one scalar struct.');
        end
        if strcmp(field_name, 'reflectors')
            item = RotationalSymmetric(item);
        elseif strcmp(field_name, 'panel_sets')
            item = PanelSet('validate',item);
        elseif strcmp(field_name, 'strut_sets')
            item = StrutSet('validate',item);
        elseif strcmp(field_name, 'discretizations')
            item = validate_discretization(item);
        end
        item_id = required_text(required_field(item, 'id'), [field_name ' id']);
        ensure_unique_id(geometry.(field_name), item_id, field_name);
        geometry.(field_name){end + 1} = item;
        geometry = validate_geometry(geometry, false);
    case 'validate'
        if numel(varargin) ~= 1
            error('AntennaGeometry:Validate', 'validate expects one geometry struct.');
        end
        geometry = validate_geometry(varargin{1}, true);
    otherwise
        error('AntennaGeometry:Action', 'Unsupported action: %s.', action);
end
end

function geometry = validate_geometry(geometry, require_complete)
if ~isstruct(geometry) || ~isscalar(geometry)
    error('AntennaGeometry:Geometry', 'geometry must be one scalar struct.');
end
geometry = normalize_lists(geometry);
required_text(required_field(geometry, 'format'), 'format');
if ~strcmp(geometry.format, 'antenna_geometry')
    error('AntennaGeometry:Format', 'Unsupported geometry format.');
end
required_text(required_field(geometry, 'schema_version'), 'schema_version');
required_text(required_field(geometry, 'id'), 'id');
required_text(required_field(geometry, 'name'), 'name');
if ~isfield(geometry, 'units') || ~strcmp(geometry.units, 'SI')
    error('AntennaGeometry:Units', 'Only explicit SI geometry is supported.');
end

geometry.reflectors = canonical_reflectors(geometry.reflectors);
for k=1:numel(geometry.panel_sets)
    geometry.panel_sets{k}=PanelSet('validate',geometry.panel_sets{k});
end
for k=1:numel(geometry.strut_sets)
    geometry.strut_sets{k}=StrutSet('validate',geometry.strut_sets{k});
end
geometry.discretizations = canonical_discretizations(geometry.discretizations);
validate_unique_ids(geometry);
validate_coordinate_systems(geometry.coordinate_systems, require_complete);
validate_component_coordinate_systems(geometry);
validate_discretization_targets(geometry);
if require_complete
    AntennaGeometryResolve(geometry);
end
end

function reflectors = canonical_reflectors(reflectors)
for index = 1:numel(reflectors)
    reflectors{index} = RotationalSymmetric(reflectors{index});
end
end

function discretizations = canonical_discretizations(discretizations)
for index = 1:numel(discretizations)
    discretizations{index} = validate_discretization(discretizations{index});
end
end

function validate_unique_ids(geometry)
fields = {'coordinate_systems', 'reflectors', 'sources', 'far_fields', 'discretizations','panel_sets','strut_sets'};
all_ids = {};
for field_index = 1:numel(fields)
    items = geometry.(fields{field_index});
    for item_index = 1:numel(items)
        id = required_text(required_field(items{item_index}, 'id'), 'component id');
        if any(strcmp(id, all_ids))
            error('AntennaGeometry:DuplicateId', 'Duplicate component id: %s.', id);
        end
        all_ids{end + 1} = id; %#ok<AGROW>
    end
end
end

function validate_coordinate_systems(coordinate_systems, require_complete)
root_count = 0;
ids = cell(1, numel(coordinate_systems));
for index = 1:numel(coordinate_systems)
    cs = coordinate_systems{index};
    required_fields = {'id', 'name', 'parent_id', 'translation_m', 'rotation_xyz_deg'};
    for field_index = 1:numel(required_fields)
        required_field(cs, required_fields{field_index});
    end
    ids{index} = required_text(cs.id, 'coordinate-system id');
    if isempty(cs.parent_id), root_count = root_count + 1; end
    row3(cs.translation_m, 'coordinate-system translation');
    row3(cs.rotation_xyz_deg, 'coordinate-system rotation');
end
if numel(unique(ids)) ~= numel(ids)
    error('AntennaGeometry:CoordinateSystem', 'Coordinate-system ids must be unique.');
end
if require_complete && root_count ~= 1
    error('AntennaGeometry:CoordinateSystem', ...
        'A complete geometry must have exactly one root coordinate system.');
end
for index = 1:numel(coordinate_systems)
    parent_id = coordinate_systems{index}.parent_id;
    if ~isempty(parent_id) && ~any(strcmp(parent_id, ids))
        error('AntennaGeometry:CoordinateSystem', ...
            'Unknown parent coordinate-system id: %s.', parent_id);
    end
end
end

function validate_component_coordinate_systems(geometry)
ids = item_ids(geometry.coordinate_systems);
fields = {'reflectors', 'sources', 'far_fields','panel_sets','strut_sets'};
for field_index = 1:numel(fields)
    items = geometry.(fields{field_index});
    for index = 1:numel(items)
        coordinate_system_id = required_text(required_field(items{index}, ...
            'coordinate_system_id'), 'coordinate_system_id');
        if ~any(strcmp(coordinate_system_id, ids))
            error('AntennaGeometry:CoordinateSystem', ...
                '%s refers to unknown coordinate system %s.', ...
                items{index}.id, coordinate_system_id);
        end
    end
end
end

function validate_discretization_targets(geometry)
reflector_ids = item_ids(geometry.reflectors);
for index = 1:numel(geometry.discretizations)
    target = geometry.discretizations{index}.reflector_id;
    if ~any(strcmp(target, reflector_ids))
        error('AntennaGeometry:Discretization', ...
            'Discretization %s refers to unknown reflector %s.', ...
            geometry.discretizations{index}.id, target);
    end
end
end

function specification = validate_discretization(specification)
if ~isstruct(specification) || ~isscalar(specification)
    error('AntennaGeometry:Discretization', ...
        'A discretization must be one scalar struct.');
end
result = struct();
result.id = required_text(required_field(specification, 'id'), 'discretization id');
result.reflector_id = required_text(required_field(specification, 'reflector_id'), ...
    'discretization reflector_id');
result.radial_count = positive_integer(required_field(specification, ...
    'radial_count'), 'radial_count');
if isfield(specification, 'azimuth_reference') && ...
        ~isempty(specification.azimuth_reference)
    azimuth_reference = specification.azimuth_reference;
else
    azimuth_reference = required_field(specification, 'azimuth_count');
end
result.azimuth_reference = positive_integer( ...
    azimuth_reference, 'azimuth_reference');
if result.radial_count < 2 || result.azimuth_reference < 3
    error('AntennaGeometry:Discretization', ...
        'radial_count >= 2 and azimuth_reference >= 3 are required.');
end
result.radial_rule = 'gauss_legendre';
result.azimuth_rule = 'sqrt_ring';
if isfield(specification, 'azimuth_rule') && ...
        ~isempty(specification.azimuth_rule)
    requested_rule = lower(strtrim(char(specification.azimuth_rule)));
    if any(strcmp(requested_rule, {'sqrt', 'sqrt_azimuth_rule'}))
        requested_rule = 'sqrt_ring';
    elseif strcmp(requested_rule, 'periodic_trapezoidal')
        requested_rule = 'sqrt_ring';
    elseif strcmp(requested_rule, 'constant_phi')
        requested_rule = 'constant';
    end
    if ~any(strcmp(requested_rule, ...
            {'sqrt_ring', 'legacy_equal_area', 'constant'}))
        error('AntennaGeometry:Discretization', ...
            'Unknown azimuth rule: %s.', requested_rule);
    end
    result.azimuth_rule = requested_rule;
end
result.azimuth_quadrature = 'periodic_trapezoidal';
if strcmp(result.azimuth_rule, 'legacy_equal_area')
    center_segments = 4;
    if isfield(specification, 'azimuth_center_segments') && ...
            ~isempty(specification.azimuth_center_segments)
        center_segments = positive_integer( ...
            specification.azimuth_center_segments, ...
            'azimuth_center_segments');
    end
    result.azimuth_center_segments = center_segments;
end
specification = result;
end

function geometry = normalize_lists(geometry)
fields = {'coordinate_systems', 'reflectors', 'sources', 'far_fields', 'discretizations','panel_sets','strut_sets'};
for index = 1:numel(fields)
    field_name = fields{index};
    if ~isfield(geometry, field_name) || isempty(geometry.(field_name))
        geometry.(field_name) = {};
    elseif isstruct(geometry.(field_name))
        geometry.(field_name) = num2cell(geometry.(field_name));
    elseif ~iscell(geometry.(field_name))
        error('AntennaGeometry:List', '%s must be a cell or struct array.', field_name);
    end
end
end

function field_name = action_to_field(action)
switch action
    case 'add_coordinate_system', field_name = 'coordinate_systems';
    case 'add_reflector', field_name = 'reflectors';
    case 'add_panel_set', field_name = 'panel_sets';
    case 'add_strut_set', field_name = 'strut_sets';
    case 'add_source', field_name = 'sources';
    case 'add_far_field', field_name = 'far_fields';
    case 'add_discretization', field_name = 'discretizations';
end
end

function ensure_unique_id(items, id, label)
if any(strcmp(id, item_ids(items)))
    error('AntennaGeometry:DuplicateId', 'Duplicate %s id: %s.', label, id);
end
end

function ids = item_ids(items)
ids = cell(1, numel(items));
for index = 1:numel(items), ids{index} = items{index}.id; end
end

function value = required_field(structure, name)
if ~isfield(structure, name)
    error('AntennaGeometry:MissingField', 'Missing required field: %s.', name);
end
value = structure.(name);
end

function value = required_text(value, label)
if isstring(value) && isscalar(value), value = char(value); end
if ~ischar(value) || isempty(strtrim(value))
    error('AntennaGeometry:Text', '%s must be nonempty text.', label);
end
value = strtrim(value);
end

function value = row3(value, label)
if ~isnumeric(value) || numel(value) ~= 3 || any(~isfinite(value(:)))
    error('AntennaGeometry:Vector', '%s must contain three finite numbers.', label);
end
value = reshape(double(value), 1, 3);
end

function value = positive_integer(value, label)
if ~isnumeric(value) || ~isscalar(value) || ~isfinite(value) || ...
        value <= 0 || value ~= round(value)
    error('AntennaGeometry:Integer', '%s must be a positive integer.', label);
end
value = double(value);
end
