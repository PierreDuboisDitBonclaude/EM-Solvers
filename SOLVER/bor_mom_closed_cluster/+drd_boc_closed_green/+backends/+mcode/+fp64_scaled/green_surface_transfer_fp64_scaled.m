function [field, info] = green_surface_transfer_fp64_scaled(source, target, phys, options)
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
    if strcmp(algorithm, 'direct') && ...
            isfield(options, 'backend_function') && ...
            ~isempty(options.backend_function)
        [field, info] = options.backend_function( ...
            source, target, phys, options);
        return;
    end
    started = tic;
    if strcmp(algorithm, 'direct') && strcmp(backend, 'mcode_serial')
        source_J_input = source_J;
        if isfield(source, 'J_mantissa_exponent') && ...
                ~isempty(source.J_mantissa_exponent)
            source_J_input = validate_scaled_source( ...
                source.J_mantissa_exponent, size(source_J));
        end
        [E, H, backend_info] = drd_boc_closed_green.backends.mcode.fp64_scaled.green_direct_scaled( ...
            source_xyz, source_J_input, source_weight, ...
            target_xyz, phys, calculate_E, options);
    elseif strcmp(algorithm, 'modal_ring')
        modal_options = options;
        modal_options.calculate_electric = calculate_E;
        modal_options.calculate_magnetic = calculate_H;
        if isfield(modal_options, 'backend_function') && ...
                ~isempty(modal_options.backend_function)
            modal_options.pairwise_backend_function = ...
                modal_options.backend_function;
            modal_options = rmfield(modal_options, 'backend_function');
        end
        [E, H, backend_info] = drd_boc_closed_green.core.green_modal_ring_scaled.solve( ...
            source, target, phys, modal_options);
    elseif strcmp(algorithm, 'modal_ring_legacy') && ...
            any(strcmp(backend, {'mcode_serial', 'serial_mcode'}))
        if isfield(source, 'J_mantissa_exponent') && ~isempty(source.J_mantissa_exponent)
            source_J = validate_scaled_source(source.J_mantissa_exponent, size(source_J));
        end
        [E, H, backend_info] = drd_boc_closed_green.backends.mcode.fp64_scaled.green_modal_ring_legacy_scaled( ...
            source_xyz, source_J, source_weight, target_xyz, ...
            phys, calculate_E, options);
    else
        error('green_surface_transfer:BackendUnavailable', ...
            ['fp64_scaled supports direct, modal_ring and ', ...
             'modal_ring_legacy with mcode_serial.']);
    end
    if ~calculate_E, E = []; end
    if ~calculate_H, H_out = []; else, H_out = H; end
    if calculate_J
        J_scaled = scaled_surface_current( ...
            target_normal, backend_info.scaled_output.H);
        J = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('to_double', J_scaled);
    else
        J = [];
        J_scaled = [];
    end
    field = struct('xyz_m', target_xyz, 'E_Vpm', E, 'H_Apm', H_out, ...
        'J_Apm', J, 'representation', 'full_finite_distance_field', ...
        'illumination_model', 'none_all_points_evaluated', ...
        'time_convention', 'exp(+j*omega*t)');
    if logical(option(options, 'return_scaled_output', false))
        field.scaled_format = 'BASE2_SCALED_COMPLEX_FP64';
        field.E_mantissa_exponent = backend_info.scaled_output.E;
        field.H_mantissa_exponent = backend_info.scaled_output.H;
        if calculate_J
            field.J_mantissa_exponent = J_scaled;
        end
    end
    precision = 'fp64_scaled';
    if isstruct(backend_info) && isfield(backend_info, 'precision')
        precision = char(backend_info.precision);
    end
    info = struct('algorithm', algorithm, 'backend', backend, ...
        'precision', precision, 'source_point_count', size(source_xyz, 1), ...
        'target_point_count', size(target_xyz, 1), ...
        'elapsed_seconds', toc(started), 'backend_info', backend_info);
end

function value = validate_scaled_source(value, expected_size)
if ~isstruct(value) || ~all(isfield(value, {'mantissa', 'exponent2'})) || ...
        ~isequal(size(value.mantissa), expected_size) || ...
        ~isequal(size(value.exponent2), expected_size)
    error('green_surface_transfer:SourcePrecision', ...
        'Scaled source-current payload is inconsistent.');
end
value = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('from_parts', value.mantissa, value.exponent2);
end

function current = scaled_surface_current(normal, magnetic)
count = size(normal, 1);
current = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('zero', [count, 3]);
for row = 1:count
    hx = scaled_value(magnetic, row, 1);
    hy = scaled_value(magnetic, row, 2);
    hz = scaled_value(magnetic, row, 3);
    n = normal(row, :);
    jx = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('add', drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', hz, 2*n(2)), ...
        drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', hy, -2*n(3)));
    jy = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('add', drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', hx, 2*n(3)), ...
        drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', hz, -2*n(1)));
    jz = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('add', drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', hy, 2*n(1)), ...
        drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('scale', hx, -2*n(2)));
    current.mantissa(row, :) = [jx.mantissa, jy.mantissa, jz.mantissa];
    current.exponent2(row, :) = [jx.exponent2, jy.exponent2, jz.exponent2];
end
end

function value = scaled_value(array, row, column)
value = drd_boc_closed_green.backends.mcode.fp64_scaled.scaled_fp64('from_parts', ...
    array.mantissa(row, column), array.exponent2(row, column));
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
