function [field, local_model, info] = local_spherical_transfer_fp64_compat(source, target, phys, options)
%LOCAL_SPHERICAL_TRANSFER Regular local spherical expansion inside source rings.
%   SOURCE requires xyz_m, J_Apm, dS_m2 and ring_id.
%   OPTIONS.expansion requires center_xyz_m and order_N.

    if nargin < 4 || isempty(options), options = struct(); end
    validate_phys(phys);
    validate_source(source);
    if ~isstruct(target) || ~isfield(target, 'xyz_m')
        error('local_spherical_transfer:Target', 'target.xyz_m is required.');
    end
    expansion = option(options, 'expansion', struct());
    if ~isstruct(expansion) || ~all(isfield(expansion, {'center_xyz_m', 'order_N'}))
        error('local_spherical_transfer:Expansion', ...
            'options.expansion requires center_xyz_m and order_N.');
    end
    algorithm = text_option(options, 'algorithm', 'regular_local_standard');
    backend = text_option(options, 'backend', 'mcode_serial');
    started = tic;
    if isfield(options, 'backend_function') && ~isempty(options.backend_function)
        [field, local_model, backend_info] = ...
            options.backend_function(source, target, phys, options);
    elseif strcmp(algorithm, 'regular_local_standard') && strcmp(backend, 'mcode_serial')
        surface = struct('x_global', double(source.xyz_m), ...
            'integration_weight', double(source.dS_m2(:)), ...
            'radial_index', double(source.ring_id(:)));
        kernel_options = struct('center_xyz_m', double(expansion.center_xyz_m), ...
            'N', double(expansion.order_N), ...
            'm_values', option(expansion, 'm_values', ...
                -double(expansion.order_N):double(expansion.order_N)), ...
            'source_hankel_family', option(options, 'source_hankel_family', 'h1'), ...
            'q1_factor', option(options, 'q1_factor', 1), ...
            'q2_factor', option(options, 'q2_factor', 1));
        [E, H, local_model] = drd_local.core.local_spherical_transfer_core( ...
            double(target.xyz_m), surface, complex(double(source.J_Apm)), ...
            phys, kernel_options);
        field = struct('xyz_m', double(target.xyz_m), 'E_Vpm', E, ...
            'H_Apm', H, 'representation', 'full_finite_distance_field', ...
            'time_convention', 'exp(+j*omega*t)');
        backend_info = struct();
    else
        error('local_spherical_transfer:BackendUnavailable', ...
            'This algorithm/backend requires options.backend_function.');
    end
    info = struct('algorithm', algorithm, 'backend', backend, ...
        'precision', 'fp64', 'elapsed_seconds', toc(started), ...
        'backend_info', backend_info);
end

function validate_source(source)
    required = {'xyz_m', 'J_Apm', 'dS_m2', 'ring_id'};
    if ~isstruct(source) || ~all(isfield(source, required))
        error('local_spherical_transfer:Source', 'Source fields are incomplete.');
    end
    n = size(source.xyz_m, 1);
    if size(source.xyz_m, 2) ~= 3 || ~isequal(size(source.J_Apm), [n, 3]) || ...
            numel(source.dS_m2) ~= n || numel(source.ring_id) ~= n
        error('local_spherical_transfer:Source', 'Source arrays are inconsistent.');
    end
end

function validate_phys(phys)
    if ~isstruct(phys) || ~all(isfield(phys, {'k', 'eta_0_imp'}))
        error('local_spherical_transfer:Phys', 'phys requires k and eta_0_imp.');
    end
end

function value = text_option(options, name, fallback)
    value = lower(strtrim(char(option(options, name, fallback))));
end

function value = option(options, name, fallback)
    value = fallback;
    if isstruct(options) && isfield(options, name) && ~isempty(options.(name))
        value = options.(name);
    end
end
