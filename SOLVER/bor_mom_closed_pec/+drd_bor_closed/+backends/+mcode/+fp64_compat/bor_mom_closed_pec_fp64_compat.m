function [result, info] = bor_mom_closed_pec_fp64_compat(source, target, phys, options)
%BOR_MOM_CLOSED_PEC Closed PEC body-of-revolution EFIE with local RWG discretization.
%   OPTIONS.operation: solve (default), currents, field, farfield or mesh.
%   The supplied meridian profile must form a closed contour ending on the axis.

    if nargin < 2 || isempty(target), target = struct(); end
    if nargin < 3, phys = struct(); end
    if nargin < 4 || isempty(options), options = struct(); end
    operation = text_option(options, 'operation', 'solve');
    request = options; request.operation = operation;
    started = tic;
    if isfield(options, 'backend_function') && ~isempty(options.backend_function)
        if ~isa(options.backend_function, 'function_handle')
            error('bor_mom_closed_pec:BackendFunction', ...
                'options.backend_function must be a function handle.');
        end
        [result, backend_detail] = options.backend_function( ...
            source, target, phys, options, 'closed');
        info = struct('algorithm', 'modal_rwg_generatrix', ...
            'backend', text_option(options, 'backend', 'native'), ...
            'precision', 'fp64', 'operation', operation, ...
            'elapsed_seconds', toc(started), ...
            'backend_detail', backend_detail);
        return;
    end
    switch operation
        case 'solve'
            require_fields(source, {'profile_rho_z_m', 'incident'});
            validate_phys(phys);
            request.meridian_rho_z_m = double(source.profile_rho_z_m);
            request.incident = normalize_incident(source.incident);
            request.phys = phys;
            if ~isfield(request, 'time_convention')
                request.time_convention = 'exp(+iwt)';
            end
            result = drd_bor_closed.core.bor_mom_closed_pec_core(request, 'closed');
        case 'mesh'
            require_fields(source, {'profile_rho_z_m'});
            request.meridian_rho_z_m = double(source.profile_rho_z_m);
            result = drd_bor_closed.core.bor_mom_closed_pec_core(request, 'closed');
        case {'currents', 'field', 'farfield'}
            require_fields(source, {'solution'});
            request.solution = source.solution;
            if strcmp(operation, 'field')
                require_fields(target, {'xyz_m'});
                request.observation_xyz_m = double(target.xyz_m);
            elseif strcmp(operation, 'farfield')
                require_fields(target, {'direction_xyz'});
                request.direction_xyz = double(target.direction_xyz);
            end
            result = drd_bor_closed.core.bor_mom_closed_pec_core(request, 'closed');
        otherwise
            error('bor_mom_closed_pec:Operation', 'Unknown operation %s.', operation);
    end
    info = struct('algorithm', 'dense_modal_rwg', 'backend', 'mcode_serial', ...
        'precision', 'fp64', 'operation', operation, ...
        'elapsed_seconds', toc(started));
end

function incident = normalize_incident(incident)
    if ~isstruct(incident) || ~isfield(incident, 'type')
        error('bor_mom_closed_pec:Incident', 'source.incident.type is required.');
    end
    kind = lower(strtrim(char(incident.type)));
    if strcmp(kind, 'electric_field_callback')
        incident.type = 'callback';
        if isfield(incident, 'evaluate_E_Vpm'), incident.evaluate_e = incident.evaluate_E_Vpm; end
    elseif strcmp(kind, 'plane_wave') && isfield(incident, 'E0_Vpm') && ...
            ~isfield(incident, 'polarization_xyz')
        incident.polarization_xyz = incident.E0_Vpm;
        if ~isfield(incident, 'amplitude'), incident.amplitude = 1; end
    end
end

function validate_phys(phys)
    if ~isstruct(phys) || ~all(isfield(phys, {'f', 'k', 'mu_0', 'epsilon_0', 'eta_0_imp'}))
        error('bor_mom_closed_pec:Phys', ...
            'phys requires f, k, mu_0, epsilon_0 and eta_0_imp.');
    end
end

function require_fields(value, names)
    if ~isstruct(value) || ~all(isfield(value, names))
        error('bor_mom_closed_pec:Input', 'Required input field is missing.');
    end
end

function value = text_option(options, name, fallback)
    value = fallback;
    if isfield(options, name) && ~isempty(options.(name)), value = options.(name); end
    value = lower(strtrim(char(value)));
end
