function [field, info] = green_surface_transfer_multiprecision_modal( ...
        source, target, phys, options, precision)
%GREEN_SURFACE_TRANSFER_MULTIPRECISION_MODAL Modal geometry with precise pairs.
algorithm = text_option(options, 'algorithm', 'modal_ring');
if strcmp(algorithm, 'modal_ring') && ...
        any(strcmp(precision, {'double_double', 'quad_double'})) && ...
        any(strcmp(text_option(options, 'backend', 'mcode_serial'), ...
        {'native_cpu', 'native_cpu_serial', 'native_cpu_parallel', 'openmp', 'cuda'}))
    [field, info] = drd_bor_closed_green.core.green_modal_compiled(source, target, phys, options, precision);
    return;
end
if ~any(strcmp(algorithm, {'modal_ring', 'modal_ring_legacy'}))
    error('green_surface_transfer:MultiprecisionAlgorithm', ...
        'Unknown multiprecision Green algorithm %s.', algorithm);
end
calculate_E = logical(option(options, 'calculate_electric', false));
calculate_H = logical(option(options, 'calculate_magnetic', true));
calculate_J = logical(option(options, 'calculate_current', true));
if calculate_J && ~calculate_H
    error('green_surface_transfer:Options', ...
        'Current output requires magnetic field output.');
end
target_normal = [];
if isfield(target, 'normal_xyz') && ~isempty(target.normal_xyz)
    target_normal = double(target.normal_xyz);
    lengths = sqrt(sum(target_normal.^2, 2));
    if ~isequal(size(target_normal), size(target.xyz_m)) || any(lengths <= 0)
        error('green_surface_transfer:TargetNormal', ...
            'target.normal_xyz must match target.xyz_m and be nonzero.');
    end
elseif calculate_J
    error('green_surface_transfer:TargetNormal', ...
        'target.normal_xyz is required when current output is requested.');
end

started = tic;
if strcmp(algorithm, 'modal_ring_legacy')
    direct_options = direct_options_from(options);
    [field, pair_info] = green_surface_transfer( ...
        source, target, phys, direct_options);
    backend_info = struct('method', ...
        'multiprecision_direct_equivalent_of_modal_ring_legacy', ...
        'pairwise', pair_info);
else
    modal_options = options;
    modal_options.calculate_electric = calculate_E;
    modal_options.calculate_magnetic = calculate_H;
    modal_options.calculate_current = false;
    modal_options = remove_if_present(modal_options, 'backend_function');
    if any(strcmp(precision, {'double_double', 'quad_double'}))
        [E, H, backend_info] = drd_bor_closed_green.core.green_modal_ring_expansion.solve( ...
            source, target, phys, modal_options);
    else
        modal_options.pairwise_backend_function = @pairwise;
        [E, H, backend_info] = drd_bor_closed_green.core.green_modal_ring.solve( ...
            source, target, phys, modal_options);
    end
    if ~calculate_E, E = []; end
    if ~calculate_H, H_output = []; else, H_output = H; end
    precise_modal = isfield(backend_info, 'precision_output');
    if calculate_J && precise_modal
        J_components = precision_surface_current( ...
            backend_info.precision_output.H, target_normal);
        J = components_to_double(J_components);
    elseif calculate_J
        J = 2 .* cross(target_normal, H, 2);
    else
        J = [];
        J_components = [];
    end
    field = struct('xyz_m', double(target.xyz_m), 'E_Vpm', E, ...
        'H_Apm', H_output, 'J_Apm', J, ...
        'representation', 'full_finite_distance_field', ...
        'illumination_model', 'none_all_points_evaluated', ...
        'time_convention', 'exp(+j*omega*t)');
    if precise_modal && logical(option( ...
            options, 'return_precision_components', false))
        if calculate_E
            field.E_precision_components = ...
                backend_info.precision_output.E;
        end
        if calculate_H
            field.H_precision_components = ...
                backend_info.precision_output.H;
        end
        if calculate_J
            field.J_precision_components = J_components;
        end
    end
end
info = struct('algorithm', algorithm, ...
    'backend', text_option(options, 'backend', 'mcode_serial'), ...
    'precision', precision, ...
    'source_point_count', size(source.xyz_m, 1), ...
    'target_point_count', size(target.xyz_m, 1), ...
    'elapsed_seconds', toc(started), 'backend_info', backend_info, ...
    'multiprecision_scope', ...
    modal_scope(precision));

    function [E_pair, H_pair, pair_info] = pairwise( ...
            pair_source, pair_target, pair_phys, pair_options)
        direct_options = direct_options_from(pair_options);
        [pair_field, pair_info] = green_surface_transfer( ...
            pair_source, pair_target, pair_phys, direct_options);
        E_pair = pair_field.E_Vpm;
        H_pair = pair_field.H_Apm;
    end

    function output = direct_options_from(input)
        output = input;
        output.algorithm = 'direct';
        output.precision = precision;
        output.calculate_current = false;
        output = remove_if_present(output, 'backend_function');
        output = remove_if_present(output, 'pairwise_backend_function');
    end
end

function value = modal_scope(precision)
if any(strcmp(precision, {'double_double', 'quad_double'}))
    value = ['Fourier extraction, mode-current synthesis, dyadic Green ', ...
        'pairs, modal reconstruction and surface-current formation'];
else
    value = ['all dyadic Green pair evaluations and pairwise ', ...
        'accumulations; modal Fourier extraction and reconstruction ', ...
        'remain FP64'];
end
end

function output = precision_surface_current(magnetic, normal)
limbs = magnetic.component_count;
np = drd_bor_closed_green.backends.mcode.quad_double.precision_expansion('from_double', normal, limbs);
length = drd_bor_closed_green.backends.mcode.quad_double.precision_expansion('sqrt', drd_bor_closed_green.backends.mcode.quad_double.precision_expansion('sum', ...
    drd_bor_closed_green.backends.mcode.quad_double.precision_expansion('multiply', np, np), 2));
n = cell(1,3);
for c = 1:3
    n{c} = drd_bor_closed_green.backends.mcode.quad_double.precision_expansion('scale', drd_bor_closed_green.backends.mcode.quad_double.precision_expansion('divide', ...
        drd_bor_closed_green.backends.mcode.quad_double.precision_expansion('from_double', normal(:,c), limbs), length), 2);
end
hx = precision_column(magnetic, 1);
hy = precision_column(magnetic, 2);
hz = precision_column(magnetic, 3);
jx = difference_scale(hz, n{2}, hy, n{3});
jy = difference_scale(hx, n{3}, hz, n{1});
jz = difference_scale(hy, n{1}, hx, n{2});
count = size(normal, 1);
output = struct('real_components', zeros(count, 3, limbs), ...
    'imag_components', zeros(count, 3, limbs), ...
    'component_count', limbs);
output.real_components(:, 1, :) = jx.real_components;
output.real_components(:, 2, :) = jy.real_components;
output.real_components(:, 3, :) = jz.real_components;
output.imag_components(:, 1, :) = jx.imag_components;
output.imag_components(:, 2, :) = jy.imag_components;
output.imag_components(:, 3, :) = jz.imag_components;
end

function value = precision_column(input, column)
count = size(input.real_components, 1);
limbs = input.component_count;
value = struct('real_components', reshape( ...
    input.real_components(:, column, :), [count, 1, limbs]), ...
    'imag_components', reshape( ...
    input.imag_components(:, column, :), [count, 1, limbs]), ...
    'component_count', limbs, 'value_size', [count, 1]);
end

function value = difference_scale(first, first_factor, second, second_factor)
value = drd_bor_closed_green.backends.mcode.quad_double.precision_expansion('add', ...
    drd_bor_closed_green.backends.mcode.quad_double.precision_expansion('multiply', first, first_factor), ...
    drd_bor_closed_green.backends.mcode.quad_double.precision_expansion('scale', drd_bor_closed_green.backends.mcode.quad_double.precision_expansion('multiply', second, second_factor), -1));
end

function value = components_to_double(input)
value = sum(input.real_components, 3) + ...
    1i .* sum(input.imag_components, 3);
end

function output = remove_if_present(input, name)
output = input;
if isfield(output, name), output = rmfield(output, name); end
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
