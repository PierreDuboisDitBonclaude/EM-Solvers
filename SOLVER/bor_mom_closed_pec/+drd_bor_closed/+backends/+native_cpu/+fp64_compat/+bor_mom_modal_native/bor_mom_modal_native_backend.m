function [result, detail] = bor_mom_modal_native_backend( ...
        source, target, phys, options, surface_kind)
%BOR_MOM_MODAL_NATIVE_BACKEND Native modal generatrix BoR-MoM adapter.

request = options;
request.operation = lower(strtrim(char(backend_value( ...
    options, 'operation', 'solve'))));
switch request.operation
    case 'solve'
        require_fields(source, {'profile_rho_z_m', 'incident'});
        if ~isstruct(phys) || ~isfield(phys, 'f')
            error('bor_mom_modal_native_backend:Phys', ...
                'phys.f is required for a solve.');
        end
        request.frequency_hz = double(phys.f);
        request.meridian_rho_z_m = double(source.profile_rho_z_m);
        request.incident = normalize_incident(source.incident);
        if ~isfield(request, 'time_convention') || ...
                isempty(request.time_convention)
            request.time_convention = 'exp(-iwt)';
        end
    case 'mesh'
        require_fields(source, {'profile_rho_z_m'});
        request.meridian_rho_z_m = double(source.profile_rho_z_m);
        if isstruct(phys) && isfield(phys, 'f')
            request.frequency_hz = double(phys.f);
        end
    case 'currents'
        require_fields(source, {'solution'});
        request.solution = source.solution;
    case 'field'
        require_fields(source, {'solution'});
        require_fields(target, {'xyz_m'});
        request.solution = source.solution;
        request.observation_xyz_m = double(target.xyz_m);
    case 'farfield'
        require_fields(source, {'solution'});
        require_fields(target, {'direction_xyz'});
        request.solution = source.solution;
        request.direction_xyz = double(target.direction_xyz);
    otherwise
        error('bor_mom_modal_native_backend:Operation', ...
            'Unknown operation %s.', request.operation);
end
result = drd_bor_closed.backends.native_cpu.fp64_compat.bor_mom_modal_native.bor_mom_modal_native(request, surface_kind);
detail = struct('implementation', 'native_modal_generatrix', ...
    'execution_backend', backend_value( ...
        options, 'execution_backend', 'parallel_cpu'), ...
    'surface_kind', surface_kind);
end

function incident = normalize_incident(incident)
if ~isstruct(incident) || ~isfield(incident, 'type')
    error('bor_mom_modal_native_backend:Incident', ...
        'source.incident.type is required.');
end
kind = lower(strtrim(char(incident.type)));
if strcmp(kind, 'electric_field_callback')
    incident.type = 'callback';
    if isfield(incident, 'evaluate_E_Vpm')
        incident.evaluate_e = incident.evaluate_E_Vpm;
    end
elseif strcmp(kind, 'plane_wave') && isfield(incident, 'E0_Vpm') && ...
        ~isfield(incident, 'polarization_xyz')
    incident.polarization_xyz = incident.E0_Vpm;
    if ~isfield(incident, 'amplitude'), incident.amplitude = 1; end
end
end

function require_fields(input, names)
if ~isstruct(input) || ~all(isfield(input, names))
    error('bor_mom_modal_native_backend:Input', ...
        'A required input field is missing.');
end
end

function result = backend_value(options, name, fallback)
result = fallback;
if isstruct(options) && isfield(options, name) && ~isempty(options.(name))
    result = options.(name);
end
end
