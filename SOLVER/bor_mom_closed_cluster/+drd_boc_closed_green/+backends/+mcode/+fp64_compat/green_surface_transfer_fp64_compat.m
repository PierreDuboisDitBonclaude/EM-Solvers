function [field, info] = green_surface_transfer_fp64_compat(source, target, phys, options)
%GREEN_SURFACE_TRANSFER Finite-distance dyadic Green surface transfer.
%   SOURCE.xyz_m, SOURCE.J_Apm and SOURCE.dS_m2 contain global SI data.
%   TARGET.xyz_m and, for currents, TARGET.normal_xyz contain target data.

    if nargin < 4 || isempty(options), options = struct(); end
    validate_phys(phys);
    [source_xyz, source_J, source_weight] = validate_source(source);
    [target_xyz, target_normal] = validate_target(target);
    algorithm = text_option(options, 'algorithm', 'direct');
    backend = text_option(options, 'backend', 'mcode_serial');
    calculate_E = logical(option(options, 'calculate_electric', false));
    calculate_H = logical(option(options, 'calculate_magnetic', true));
    calculate_J = logical(option(options, 'calculate_current', true));
    if calculate_J && isempty(target_normal)
        error('green_surface_transfer:TargetNormal', ...
            'target.normal_xyz is required when current output is requested.');
    end
    if calculate_J && ~calculate_H
        error('green_surface_transfer:Options', 'Current output requires magnetic field output.');
    end
    started = tic;
    if strcmp(algorithm, 'modal_ring') && ...
            isfield(options, 'backend_function') && ...
            ~isempty(options.backend_function)
        if strcmpi(char(option(options, 'cuda_kernel_variant', '')), 'mixed')
            error('green_surface_transfer:ModalMixed', ...
                'Mixed Precision is intentionally unavailable for Modal Ring.');
        end
        modal_options = options;
        modal_options.calculate_electric = calculate_E;
        modal_options.calculate_magnetic = calculate_H;
        modal_options.pairwise_backend_function = options.backend_function;
        modal_options = rmfield(modal_options, 'backend_function');
        [E, H, backend_info] = drd_boc_closed_green.core.green_modal_ring.solve( ...
            source, target, phys, modal_options);
    elseif isfield(options, 'backend_function') && ~isempty(options.backend_function)
        [E, H, backend_info] = options.backend_function(source, target, phys, options);
    elseif strcmp(algorithm, 'direct') && strcmp(backend, 'mcode_serial')
        [E, H, backend_info] = drd_boc_closed_green.core.green_direct.solve( ...
            source_xyz, source_J, source_weight, ...
            target_xyz, phys, calculate_E, options);
    elseif strcmp(algorithm, 'modal_ring_legacy') && ...
            any(strcmp(backend, {'mcode_serial', 'matlab_gpu'}))
        modal_options = options;
        modal_options.calculate_electric = calculate_E;
        if strcmp(backend, 'matlab_gpu')
            modal_options.backend = 'gpu';
        else
            modal_options.backend = 'cpu';
        end
        [E, H, backend_info] = drd_boc_closed_green.core.green_modal_ring_legacy.solve( ...
            target_xyz, source_xyz, source_J, source_weight, ...
            phys, modal_options);
    elseif strcmp(algorithm, 'modal_ring') && ...
            any(strcmp(backend, {'mcode_serial', 'matlab_gpu'}))
        modal_options = options;
        modal_options.calculate_electric = calculate_E;
        modal_options.calculate_magnetic = calculate_H;
        if strcmp(backend, 'matlab_gpu')
            modal_options.backend = 'gpu';
        else
            modal_options.backend = 'cpu';
        end
        [E, H, backend_info] = drd_boc_closed_green.core.green_modal_ring.solve( ...
            source, target, phys, modal_options);
    else
        error('green_surface_transfer:BackendUnavailable', ...
            ['Use direct, modal_ring or modal_ring_legacy with ', ...
             'mcode_serial, or pass options.backend_function.']);
    end
    if ~calculate_E, E = []; end
    if ~calculate_H, H_out = []; else, H_out = H; end
    if calculate_J, J = 2 .* cross(target_normal, H, 2); else, J = []; end
    field = struct('xyz_m', target_xyz, 'E_Vpm', E, 'H_Apm', H_out, ...
        'J_Apm', J, 'representation', 'full_finite_distance_field', ...
        'illumination_model', 'none_all_points_evaluated', ...
        'time_convention', 'exp(+j*omega*t)');
    precision = 'fp64';
    if isstruct(backend_info) && isfield(backend_info, 'precision')
        precision = char(backend_info.precision);
    end
    info = struct('algorithm', algorithm, 'backend', backend, ...
        'precision', precision, 'source_point_count', size(source_xyz, 1), ...
        'target_point_count', size(target_xyz, 1), ...
        'elapsed_seconds', toc(started), 'backend_info', backend_info);
end

function [xyz, current, weight] = validate_source(source)
    required = {'xyz_m', 'J_Apm', 'dS_m2'};
    if ~isstruct(source) || ~all(isfield(source, required))
        error('green_surface_transfer:Source', ...
            'source.xyz_m, source.J_Apm and source.dS_m2 are required.');
    end
    xyz = double(source.xyz_m); current = complex(double(source.J_Apm));
    weight = double(source.dS_m2(:));
    if size(xyz, 2) ~= 3 || ~isequal(size(current), size(xyz)) || ...
            numel(weight) ~= size(xyz, 1) || any(~isfinite(xyz(:))) || ...
            any(~isfinite(weight)) || any(weight <= 0)
        error('green_surface_transfer:Source', 'Source arrays are inconsistent.');
    end
end

function [xyz, normal] = validate_target(target)
    if ~isstruct(target) || ~isfield(target, 'xyz_m')
        error('green_surface_transfer:Target', 'target.xyz_m is required.');
    end
    xyz = double(target.xyz_m); normal = [];
    if size(xyz, 2) ~= 3 || isempty(xyz) || any(~isfinite(xyz(:)))
        error('green_surface_transfer:Target', 'Target points must be finite N-by-3 data.');
    end
    if isfield(target, 'normal_xyz') && ~isempty(target.normal_xyz)
        normal = double(target.normal_xyz);
        if ~isequal(size(normal), size(xyz)) || any(~isfinite(normal(:)))
            error('green_surface_transfer:Target', 'Target normals must match target points.');
        end
        lengths = sqrt(sum(normal.^2, 2));
        if any(lengths <= 0), error('green_surface_transfer:Target', 'Target normals must be nonzero.'); end
        normal = bsxfun(@rdivide, normal, lengths);
    end
end

function validate_phys(phys)
    if ~isstruct(phys) || ~all(isfield(phys, {'f', 'k', 'mu_0'}))
        error('green_surface_transfer:Phys', 'phys requires f, k and mu_0.');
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
