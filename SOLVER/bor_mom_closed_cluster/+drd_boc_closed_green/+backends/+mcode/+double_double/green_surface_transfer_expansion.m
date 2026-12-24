function [field, info] = green_surface_transfer_expansion( ...
        source, target, phys, options, limbs, precision, format)
%GREEN_SURFACE_TRANSFER_EXPANSION Direct dyadic Green sum in expansions.
if isfield(options, 'backend_function') && ~isempty(options.backend_function)
    [field, info] = options.backend_function(source, target, phys, options);
    return;
end
if ~strcmp(text_option(options, 'algorithm', 'direct'), 'direct')
    error('green_surface_transfer:MultiprecisionAlgorithm', ...
        ['Modal Ring and Modal Ring Legacy retain separate implementations; ', ...
         'select direct for this precision path.']);
end
validate_phys(phys);
[source_xyz, source_J, source_weight, source_precision] = ...
    validate_source(source, limbs);
[target_xyz, target_normal] = validate_target(target);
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
target_count = size(target_xyz, 1);
source_count = size(source_xyz, 1);
E = complex(zeros(target_count, 3)); H = complex(zeros(target_count, 3));
J = complex(zeros(target_count, 3));
E_values = cell(target_count, 3); H_values = cell(target_count, 3);
J_values = cell(target_count, 3);
pi_value = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('pi', limbs);
four_pi = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('scale', pi_value, 4);
one = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('from_double', 1, limbs);
k_value = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('from_double', phys.k, limbs);
k_squared = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('multiply', k_value, k_value);
electric_factor = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('from_double', -1i, limbs);
electric_factor = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('scale', electric_factor, 2);
electric_factor = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('multiply', electric_factor, pi_value);
electric_factor = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('scale', electric_factor, phys.f);
electric_factor = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('scale', electric_factor, phys.mu_0);
for target_index = 1:target_count
    Esum = zero_vector(limbs); Hsum = zero_vector(limbs);
    for source_index = 1:source_count
        delta = cell(1, 3);
        distance_squared = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('zero', [1, 1], limbs);
        for coordinate = 1:3
            delta{coordinate} = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('add', ...
                drd_boc_closed_green.backends.mcode.double_double.precision_expansion('from_double', target_xyz(target_index, coordinate), limbs), ...
                drd_boc_closed_green.backends.mcode.double_double.precision_expansion('from_double', -source_xyz(source_index, coordinate), limbs));
            distance_squared = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('add', distance_squared, ...
                drd_boc_closed_green.backends.mcode.double_double.precision_expansion('multiply', delta{coordinate}, delta{coordinate}));
        end
        distance = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('sqrt', distance_squared);
        if drd_boc_closed_green.backends.mcode.double_double.precision_expansion('to_double', distance) <= 0
            error('green_surface_transfer:CoincidentPoints', ...
                'Source and target points must not coincide.');
        end
        direction = cell(1, 3);
        for coordinate = 1:3
            direction{coordinate} = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('divide', ...
                delta{coordinate}, distance);
        end
        kr = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('multiply', k_value, distance);
        phase = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('divide', ...
            drd_boc_closed_green.backends.mcode.double_double.precision_expansion('cis', drd_boc_closed_green.backends.mcode.double_double.precision_expansion('scale', kr, -1), limbs), ...
            four_pi);
        distance2 = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('multiply', distance, distance);
        distance3 = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('multiply', distance2, distance);
        G1 = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('multiply', phase, ...
            drd_boc_closed_green.backends.mcode.double_double.precision_expansion('divide', drd_boc_closed_green.backends.mcode.double_double.precision_expansion('scale', ...
                drd_boc_closed_green.backends.mcode.double_double.precision_expansion('add', one, drd_boc_closed_green.backends.mcode.double_double.precision_expansion('scale', kr, 1i)), -1), ...
                distance2));
        gradient = cell(1, 3);
        current = cell(1, 3);
        for component = 1:3
            gradient{component} = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('multiply', G1, direction{component});
            current{component} = source_current_value( ...
                source_J, source_precision, source_index, component, limbs);
        end
        Hterm = {difference_product(gradient{2}, current{3}, gradient{3}, current{2}), ...
            difference_product(gradient{3}, current{1}, gradient{1}, current{3}), ...
            difference_product(gradient{1}, current{2}, gradient{2}, current{1})};
        for component = 1:3
            Hsum{component} = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('add', Hsum{component}, ...
                drd_boc_closed_green.backends.mcode.double_double.precision_expansion('scale', Hterm{component}, source_weight(source_index)));
        end
        if calculate_E
            G = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('divide', phase, distance);
            kr2 = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('multiply', kr, kr);
            G2_numerator = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('add', ...
                drd_boc_closed_green.backends.mcode.double_double.precision_expansion('from_double', 2, limbs), ...
                drd_boc_closed_green.backends.mcode.double_double.precision_expansion('add', drd_boc_closed_green.backends.mcode.double_double.precision_expansion('scale', kr, 2i), ...
                    drd_boc_closed_green.backends.mcode.double_double.precision_expansion('scale', kr2, -1)));
            G2 = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('multiply', phase, ...
                drd_boc_closed_green.backends.mcode.double_double.precision_expansion('divide', G2_numerator, distance3));
            derivative = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('divide', G1, distance);
            radial_current = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('zero', [1, 1], limbs);
            for component = 1:3
                radial_current = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('add', radial_current, ...
                    drd_boc_closed_green.backends.mcode.double_double.precision_expansion('multiply', current{component}, direction{component}));
            end
            for component = 1:3
                radial = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('multiply', direction{component}, radial_current);
                transverse = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('add', current{component}, ...
                    drd_boc_closed_green.backends.mcode.double_double.precision_expansion('scale', radial, -1));
                hessian = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('add', ...
                    drd_boc_closed_green.backends.mcode.double_double.precision_expansion('multiply', G2, radial), ...
                    drd_boc_closed_green.backends.mcode.double_double.precision_expansion('multiply', derivative, transverse));
                dyadic = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('add', ...
                    drd_boc_closed_green.backends.mcode.double_double.precision_expansion('multiply', G, current{component}), ...
                    drd_boc_closed_green.backends.mcode.double_double.precision_expansion('divide', hessian, k_squared));
                Esum{component} = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('add', Esum{component}, ...
                    drd_boc_closed_green.backends.mcode.double_double.precision_expansion('scale', dyadic, source_weight(source_index)));
            end
        end
    end
    for component = 1:3
        H_values{target_index, component} = Hsum{component};
        H(target_index, component) = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('to_double', Hsum{component});
        if calculate_E
            E_values{target_index, component} = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('multiply', ...
                Esum{component}, electric_factor);
            E(target_index, component) = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('to_double', ...
                E_values{target_index, component});
        else
            E_values{target_index, component} = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('zero', [1, 1], limbs);
        end
    end
    if calculate_J
        n = target_normal(target_index, :);
        np = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('from_double', n, limbs);
        length = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('sqrt', drd_boc_closed_green.backends.mcode.double_double.precision_expansion('sum', ...
            drd_boc_closed_green.backends.mcode.double_double.precision_expansion('multiply', np, np), 2));
        nn = cell(1,3);
        for c = 1:3
            nn{c} = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('divide', ...
                drd_boc_closed_green.backends.mcode.double_double.precision_expansion('from_double', n(c), limbs), length);
        end
        Jrow = {difference_product(Hsum{3},nn{2},Hsum{2},nn{3}), ...
            difference_product(Hsum{1},nn{3},Hsum{3},nn{1}), ...
            difference_product(Hsum{2},nn{1},Hsum{1},nn{2})};
        Jrow = cellfun(@(v) drd_boc_closed_green.backends.mcode.double_double.precision_expansion('scale',v,2),Jrow,'UniformOutput',false);
        for component = 1:3
            J_values{target_index, component} = Jrow{component};
            J(target_index, component) = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('to_double', Jrow{component});
        end
    end
end
if ~calculate_E, E = []; end
if ~calculate_H, H = []; end
if ~calculate_J, J = []; end
field = struct('xyz_m', target_xyz, 'E_Vpm', E, 'H_Apm', H, 'J_Apm', J, ...
    'representation', 'full_finite_distance_field', ...
    'illumination_model', 'none_all_points_evaluated', ...
    'time_convention', 'exp(+j*omega*t)');
if logical(option(options, 'return_precision_components', false))
    field.precision_format = format;
    if calculate_E, field.E_precision_components = pack(E_values, target_count, limbs); end
    if calculate_H, field.H_precision_components = pack(H_values, target_count, limbs); end
    if calculate_J, field.J_precision_components = pack(J_values, target_count, limbs); end
end
info = struct('algorithm', 'direct', 'backend', 'mcode_serial', ...
    'precision', precision, 'source_point_count', source_count, ...
    'target_point_count', target_count, 'elapsed_seconds', toc(started));
end

function vector = zero_vector(limbs)
vector = cell(1, 3); for component = 1:3, vector{component} = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('zero', [1, 1], limbs); end
end
function value = difference_product(a, b, c, d)
value = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('add', drd_boc_closed_green.backends.mcode.double_double.precision_expansion('multiply', a, b), ...
    drd_boc_closed_green.backends.mcode.double_double.precision_expansion('scale', drd_boc_closed_green.backends.mcode.double_double.precision_expansion('multiply', c, d), -1));
end
function value = difference_scale(a, af, b, bf)
value = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('add', drd_boc_closed_green.backends.mcode.double_double.precision_expansion('scale', a, af), ...
    drd_boc_closed_green.backends.mcode.double_double.precision_expansion('scale', b, -bf));
end
function packed = pack(values, count, limbs)
real_components = zeros(count, 3, limbs); imag_components = zeros(count, 3, limbs);
for row = 1:count
    for column = 1:3
        real_components(row,column,:) = reshape( ...
            values{row,column}.real_components, [1,1,limbs]);
        imag_components(row,column,:) = reshape( ...
            values{row,column}.imag_components, [1,1,limbs]);
    end
end
packed = struct('real_components', real_components, 'imag_components', imag_components, 'component_count', limbs);
end

function [xyz, current, weight, precision] = validate_source(source, limbs)
required = {'xyz_m','J_Apm','dS_m2'};
if ~isstruct(source) || ~all(isfield(source,required)), error('green_surface_transfer:Source','Missing source data.'); end
xyz=double(source.xyz_m); current=complex(double(source.J_Apm)); weight=double(source.dS_m2(:));
if size(xyz,2)~=3 || ~isequal(size(current),size(xyz)) || numel(weight)~=size(xyz,1) || any(weight<=0)
    error('green_surface_transfer:Source','Source arrays are inconsistent.');
end
precision = [];
if isfield(source, 'J_precision_components') && ...
        ~isempty(source.J_precision_components)
    precision = source.J_precision_components;
    if ~isstruct(precision) || ...
            ~all(isfield(precision, {'real_components', ...
                'imag_components', 'component_count'})) || ...
            precision.component_count ~= limbs || ...
            ~isequal(size(precision.real_components), ...
                [size(current), limbs]) || ...
            ~isequal(size(precision.imag_components), ...
                [size(current), limbs])
        error('green_surface_transfer:SourcePrecision', ...
            'Source-current precision payload is inconsistent.');
    end
end
end
function value = source_current_value(current, precision, row, column, limbs)
if isempty(precision)
    value = drd_boc_closed_green.backends.mcode.double_double.precision_expansion('from_double', current(row, column), limbs);
    return;
end
value = struct('real_components', reshape( ...
    precision.real_components(row, column, :), [1, 1, limbs]), ...
    'imag_components', reshape( ...
    precision.imag_components(row, column, :), [1, 1, limbs]), ...
    'component_count', limbs, 'value_size', [1, 1]);
end
function [xyz, normal] = validate_target(target)
if ~isstruct(target)||~isfield(target,'xyz_m'), error('green_surface_transfer:Target','target.xyz_m is required.'); end
xyz=double(target.xyz_m); normal=[];
if isfield(target,'normal_xyz')&&~isempty(target.normal_xyz)
    normal=double(target.normal_xyz);
end
end
function validate_phys(phys)
if ~isstruct(phys)||~all(isfield(phys,{'f','k','mu_0'})), error('green_surface_transfer:Phys','phys requires f, k and mu_0.'); end
end
function value=text_option(options,name,fallback), value=lower(strtrim(char(option(options,name,fallback)))); end
function value=option(options,name,fallback), value=fallback; if isstruct(options)&&isfield(options,name)&&~isempty(options.(name)), value=options.(name); end, end
