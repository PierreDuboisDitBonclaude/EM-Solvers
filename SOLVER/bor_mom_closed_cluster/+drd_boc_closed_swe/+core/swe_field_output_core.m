function [result, info] = swe_field_output_core( ...
        result, info, model, phys, options, precision)
%SWE_FIELD_OUTPUT_CORE Carry precise fields into the global output.
fields=info.evaluation.backend_detail;
for key={'E_precision_components','H_precision_components'}
    if isfield(fields,key{1})
        p=fields.(key{1});
        if any(~isfinite(p.real_components(:))) || any(~isfinite(p.imag_components(:)))
            error('swe_field:PhysicalInputRange','The selected geometry or dimensionless argument is outside the supported range.');
        end
    end
end
if strcmp(precision,'mpfr') || (isfield(options,'backend') && any(strcmp(options.backend,{'native_cpu','cuda'})))
    [result,info] = drd_boc_closed_swe.core.swe_field_compiled_output_core(result,info,model,phys,options);
    return;
end
detail = info.evaluation.backend_detail;
required = {'E_precision_components', 'H_precision_components'};
if ~isstruct(detail) || ~all(isfield(detail, required))
    error('swe_field:PrecisionBackendContract', ...
        ['A DD, QD or MPFR point evaluator must return canonical ', ...
         'field components before public output conversion.']);
end

electric = unpack(detail.E_precision_components);
magnetic = unpack(detail.H_precision_components);
limbs = detail.E_precision_components.component_count;
if detail.H_precision_components.component_count ~= limbs
    error('swe_field:PrecisionBackendContract', ...
        'Electric and magnetic precision payloads are inconsistent.');
end
pi_value = expansion_pi(limbs);
wave_number=sfrom_x(xfrom(phys.k,limbs));
rotation=num2cell(double(model.rotation_local_to_global).');
if isfield(options,'precision_inputs')
    p=options.precision_inputs; rotation=physical_cells(p.rotation,limbs).';
    if p.k_mode==1, wave_number=physical_scaled_scalar(p.k,limbs);
    elseif p.k_mode==2, wave_number=sdivide(sfrom_x(xscale(pi_value,2)),physical_scaled_scalar(p.lambda,limbs));
    else, wave_number=smultiply_x(sdivide(physical_scaled_scalar(p.f,limbs),physical_scaled_scalar(p.c,limbs)),xscale(pi_value,2)); end
elseif all(isfield(phys,{'f','c'}))
    wave_number=sfrom_x(xdivide(xmultiply(xscale(pi_value,2),xfrom(phys.f,limbs)),xfrom(phys.c,limbs)));
end
electric = rotate(conjugate(electric), rotation, limbs);
magnetic = rotate(conjugate(magnetic), rotation, limbs);

operation = lower(strtrim(char(info.operation)));
switch operation
    case {'far_pattern', 'far_at_radius', 'far_grid'}
        pi_value = expansion_pi(limbs);
        normalization=smultiply_x(wave_number,xsqrt(xscale(pi_value,4)));
        electric = divide_array(electric, normalization);
        magnetic = divide_array(magnetic, normalization);
        directions = double(result.direction_xyz);
        if isfield(options,'precision_target') && isstruct(options.precision_target) && ...
                isfield(options.precision_target,'direction_xyz')
            directions = double(options.precision_target.direction_xyz);
        end
        if strcmp(operation,'far_grid')
            directions = cell(size(result.direction_xyz));
            for row = 1:size(directions,1)
                p = mod(row-1,result.grid.ps);
                t = floor((row-1)/result.grid.ps)+1;
                directions(row,:) = generated_direction_core(result.grid.mu(t),result.grid.ts,p,limbs);
            end
        else
            if isfield(options,'precision_inputs')
                directions=physical_directions(options.precision_inputs.direction,limbs);
            end
            directions = normalize_vectors(directions,limbs);
        end
        if isfield(options,'precision_inputs')
            p=options.precision_inputs;
            center=physical_scaled(p.center,limbs); origin=physical_scaled(p.origin,limbs);
            reference=physical_scaled(p.reference,limbs); global_center=p.global_center;
        else
            center=physical_scaled(drd_boc_closed_swe.core.swe_field_real_input('canonical',model.plan.center_xyz_m),limbs);
            origin=physical_scaled(drd_boc_closed_swe.core.swe_field_real_input('canonical',model.translation_xyz_m),limbs);
            reference=physical_scaled(drd_boc_closed_swe.core.swe_field_real_input('canonical',result.reference_origin_xyz_m),limbs);
            global_center=false;
        end
        center_global=cell(1,3);
        for c=1:3
            if global_center, center_global{c}=center{c};
            else
                center_global{c}=origin{c};
                for j=1:3, center_global{c}=sadd(center_global{c},smultiply_x(center{j},rotation{j,c})); end
            end
            center_global{c}=ssubtract(center_global{c},reference{c});
        end
        electric = apply_phase(electric, directions, ...
            center_global, wave_number, pi_value, limbs);
        magnetic = apply_phase(magnetic, directions, ...
            center_global, wave_number, pi_value, limbs);
        if strcmp(operation, 'far_at_radius')
            radius=sfrom_x(xfrom(double(result.observation_radius_m),limbs));
            if isfield(options,'precision_inputs'), radius=physical_scaled_scalar(options.precision_inputs.radius,limbs); end
            angle=xscale(real_argument(smultiply(wave_number,radius)),-1);
            [phase_sine, phase_cosine] = xsincos(angle, pi_value);
            radial=cdivide_sr(cfrom_xy(phase_cosine,phase_sine),radius);
            electric = multiply_array(electric, radial);
            magnetic = multiply_array(magnetic, radial);
        end
end

electric_payload = pack(electric, precision, 'global_output');
magnetic_payload = pack(magnetic, precision, 'global_output');
detail.E_precision_components = electric_payload;
detail.H_precision_components = magnetic_payload;
detail.mantissa_exponent_propagated = true;
detail.mantissa_exponent_propagated_to_output = true;
detail.precision_output_frame = 'global_output';
if logical_option(options,'return_scaled_output',false)
    detail.scaled_output = struct('format','BASE2_SCALED_COMPLEX_FP64', ...
        'frame','global_output','E',legacy_scaled(electric_payload), ...
        'H',legacy_scaled(magnetic_payload));
elseif isfield(detail,'scaled_output')
    detail = rmfield(detail,'scaled_output');
end

calculate_electric = logical_option(options, 'calculate_electric', true);
calculate_magnetic = logical_option(options, 'calculate_magnetic', true);
electric_visible = approximate(electric);
magnetic_visible = approximate(magnetic);
if any(strcmp(operation, {'far_pattern', 'far_grid'}))
    if calculate_electric, result.E_radiation_V = electric_visible;
    else, result.E_radiation_V = []; end
    if calculate_magnetic, result.H_radiation_A = magnetic_visible;
    else, result.H_radiation_A = []; end
else
    if calculate_electric, result.E_Vpm = electric_visible;
    else, result.E_Vpm = []; end
    if calculate_magnetic, result.H_Apm = magnetic_visible;
    else, result.H_Apm = []; end
end

current_payload = [];
if strcmp(operation, 'surface')
    normal = double(result.normal_xyz);
    if isfield(options,'precision_target') && isstruct(options.precision_target) && ...
            isfield(options.precision_target,'normal_xyz')
        normal = double(options.precision_target.normal_xyz);
    end
    if isfield(options,'precision_inputs'), normal=physical_directions(options.precision_inputs.normal,limbs); end
    current = cross_real(normalize_vectors(normal,limbs), magnetic, limbs);
    current = scale_array(current, xfrom(2, limbs));
    current_payload = pack(current, precision, 'global_output');
    result.J_Apm = approximate(current);
    detail.J_precision_components = current_payload;
end

if calculate_electric
    result.E_precision_components = electric_payload;
end
if calculate_magnetic
    result.H_precision_components = magnetic_payload;
end
if ~isempty(current_payload)
    result.J_precision_components = current_payload;
end
info.evaluation.backend_detail = detail;
end

function world = generated_direction_core(seed,ts,p,limbs)
z = xfrom(seed,limbs); one = xfrom(1,limbs);
for iteration = 1:20
    previous = one; pn = z;
    for n = 2:ts
        next = xdivide(xsubtract(xscale(xmultiply(z,pn),2*n-1),xscale(previous,n-1)),xfrom(n,limbs));
        previous = pn; pn = next;
    end
    derivative = xdivide(xscale(xsubtract(xmultiply(z,pn),previous),ts),xsubtract(xmultiply(z,z),one));
    next = xsubtract(z,xdivide(pn,derivative));
    if isequal(next,z), break; end
    z = next;
end
st = xsqrt(xsubtract(one,xmultiply(z,z)));
angle = xdivide(xscale(expansion_pi(limbs),2*p),xfrom(2*ts-1,limbs));
[sp,cp] = xsincos(angle,expansion_pi(limbs));
world = {xmultiply(st,cp),xmultiply(st,sp),z};
end

function value = legacy_scaled(p)
e = max(double(p.real_exponent2),double(p.imag_exponent2));
value = struct('mantissa',complex( ...
    pow2(sum(p.real_components,3),double(p.real_exponent2)-e), ...
    pow2(sum(p.imag_components,3),double(p.imag_exponent2)-e)), 'exponent2',e);
end

function values = unpack(payload)
required = {'real_components', 'imag_components', ...
    'real_exponent2', 'imag_exponent2', 'component_count'};
if ~isstruct(payload) || ~all(isfield(payload, required))
    error('swe_field:PrecisionBackendContract', ...
        'A field precision payload is incomplete.');
end
limbs = double(payload.component_count);
shape = size(payload.real_components);
if numel(shape) < 3, shape(3) = 1; end
if shape(2) ~= 3 || shape(3) ~= limbs || ...
        ~isequal(size(payload.imag_components), size(payload.real_components)) || ...
        ~isequal(size(payload.real_exponent2), shape(1:2)) || ...
        ~isequal(size(payload.imag_exponent2), shape(1:2))
    error('swe_field:PrecisionBackendContract', ...
        'A field precision payload has inconsistent dimensions.');
end
values = cell(shape(1), 3);
for row = 1:shape(1)
    for column = 1:3
        values{row, column} = cfrom_sr( ...
            struct('m', reshape(payload.real_components( ...
                row, column, :), 1, limbs), ...
                'e', double(payload.real_exponent2(row, column))), ...
            struct('m', reshape(payload.imag_components( ...
                row, column, :), 1, limbs), ...
                'e', double(payload.imag_exponent2(row, column))));
    end
end
end

function payload = pack(values, precision, frame)
[rows, columns] = size(values);
limbs = numel(values{1}.r.m);
real_components = zeros(rows, columns, limbs);
imag_components = zeros(rows, columns, limbs);
real_exponent2 = zeros(rows, columns, 'int64');
imag_exponent2 = zeros(rows, columns, 'int64');
for row = 1:rows
    for column = 1:columns
        value = values{row, column};
        real_components(row, column, :) = reshape(value.r.m, 1, 1, limbs);
        imag_components(row, column, :) = reshape(value.i.m, 1, 1, limbs);
        real_exponent2(row, column) = int64(value.r.e);
        imag_exponent2(row, column) = int64(value.i.e);
    end
end
payload = struct('format_id', 'drd_scaled_complex_expansion_v1', ...
    'precision', precision, 'frame', frame, ...
    'real_components', real_components, ...
    'imag_components', imag_components, ...
    'real_exponent2', real_exponent2, ...
    'imag_exponent2', imag_exponent2, ...
    'component_count', limbs);
end

function output = conjugate(input)
output = input;
for index = 1:numel(input)
    output{index}.i = snegate(input{index}.i);
end
end

function output = rotate(input, matrix, limbs)
rows = size(input, 1);
output = cell(rows, 3);
for row = 1:rows
    for column = 1:3
        value = czero(limbs);
        for source = 1:3
            value = cadd(value, cmultiply_x(input{row, source}, ...
                xfrom(matrix{source, column}, limbs)));
        end
        output{row, column} = value;
    end
end
end

function output = divide_array(input, divisor)
output = input;
for index = 1:numel(input)
    output{index} = cdivide_sr(input{index}, divisor);
end
end

function output = scale_array(input, factor)
output = input;
for index = 1:numel(input)
    output{index} = cmultiply_x(input{index}, factor);
end
end

function output = multiply_array(input, factor)
output = input;
for index = 1:numel(input)
    output{index} = cmultiply(input{index}, factor);
end
end

function output = apply_phase(input, directions, offset, wave_number, ...
        pi_value, limbs)
output = input;

k = wave_number;
for row = 1:size(input, 1)
    distance=szero(limbs);
    for component=1:3
        distance=sadd(distance,smultiply_x(offset{component},directions{row,component}));
    end
    angle=real_argument(smultiply(k,distance));
    [phase_sine, phase_cosine] = xsincos(angle, pi_value);
    phase = cfrom_xy(phase_cosine, phase_sine);
    for component = 1:3
        output{row, component} = ...
            cmultiply(input{row, component}, phase);
    end
end
end

function value=physical_scaled_scalar(p,limbs)
values=physical_scaled(p,limbs); value=values{1};
end
function values=physical_scaled(p,limbs)
values=cell(size(p.real_components,1),size(p.real_components,2));
m=reshape(p.real_components,[],p.component_count);
e=reshape(p.real_exponent2,[],p.component_count);
for index=1:numel(values)
    s=szero(limbs);
    for l=1:p.component_count, s=sadd(s,snormalize(xfrom(m(index,l),limbs),double(e(index,l)))); end
    values{index}=s;
end
end
function values=physical_cells(p,limbs)
values=physical_scaled(p,limbs);
for index=1:numel(values), values{index}=real_argument(values{index}); end
end
function values=physical_directions(p,limbs)
values=physical_scaled(p,limbs);
for row=1:size(values,1)
    norm2=szero(limbs);
    for c=1:3, norm2=sadd(norm2,smultiply(values{row,c},values{row,c})); end
    length=scaled_sqrt(norm2);
    for c=1:3, values{row,c}=real_argument(sdivide(values{row,c},length)); end
end
end
function value=real_argument(s)
value=pow2(s.m,s.e);
if any(~isfinite(value)) || (any(s.m~=0) && ~any(value~=0))
    error('swe_field:PhysicalInputRange','A dimensionless physical output argument exceeds the selected real range.');
end
end
function s=scaled_sqrt(s)
if mod(s.e,2), s.m=xscale(s.m,2); s.e=s.e-1; end
s=snormalize(xsqrt(s.m),s.e/2);
end
function s=sdivide(a,b)
s=snormalize(xdivide(a.m,b.m),a.e-b.e);
end
function value=cdivide_sr(input,divisor)
value=cfrom_sr(sdivide(input.r,divisor),sdivide(input.i,divisor));
end

function values = normalize_vectors(input, limbs)
if ~iscell(input), input=num2cell(input); end
values = cell(size(input));
for row = 1:size(input,1)
    scale=max(cellfun(@(x) abs(x(1)),input(row,:)));
    norm2 = xzero(limbs);
    for c = 1:3
        values{row,c} = xdivide(xfrom(input{row,c},limbs),xfrom(scale,limbs));
        norm2 = xadd(norm2,xmultiply(values{row,c},values{row,c}));
    end
    length = xsqrt(norm2);
    for c = 1:3, values{row,c} = xdivide(values{row,c},length); end
end
end

function output = cross_real(normal, input, limbs)
rows = size(input, 1);
output = cell(rows, 3);
for row = 1:rows
    output{row, 1} = csubtract( ...
        cmultiply_x(input{row, 3}, normal{row, 2}), ...
        cmultiply_x(input{row, 2}, normal{row, 3}));
    output{row, 2} = csubtract( ...
        cmultiply_x(input{row, 1}, normal{row, 3}), ...
        cmultiply_x(input{row, 3}, normal{row, 1}));
    output{row, 3} = csubtract( ...
        cmultiply_x(input{row, 2}, normal{row, 1}), ...
        cmultiply_x(input{row, 1}, normal{row, 2}));
end
end

function value = approximate(input)
value = complex(zeros(size(input)));
for index = 1:numel(input)
    value(index) = sapprox(input{index}.r) + 1i .* sapprox(input{index}.i);
end
end

function value = czero(limbs)
value = cfrom_sr(szero(limbs), szero(limbs));
end

function value = cfrom_xy(real_value, imag_value)
value = cfrom_sr(sfrom_x(real_value), sfrom_x(imag_value));
end

function value = cfrom_sr(real_value, imag_value)
value = struct('r', real_value, 'i', imag_value);
end

function value = cadd(first, second)
value = cfrom_sr(sadd(first.r, second.r), sadd(first.i, second.i));
end

function value = csubtract(first, second)
value = cadd(first, cfrom_sr(snegate(second.r), snegate(second.i)));
end

function value = cmultiply(first, second)
value = cfrom_sr(ssubtract(smultiply(first.r, second.r), ...
    smultiply(first.i, second.i)), sadd(smultiply(first.r, second.i), ...
    smultiply(first.i, second.r)));
end

function value = cmultiply_x(input, factor)
value = cfrom_sr(smultiply_x(input.r, factor), ...
    smultiply_x(input.i, factor));
end

function value = cdivide_x(input, divisor)
value = cfrom_sr(sdivide_x(input.r, divisor), ...
    sdivide_x(input.i, divisor));
end

function value = szero(limbs)
value = struct('m', xzero(limbs), 'e', 0);
end

function value = sfrom_x(input)
value = snormalize(input, 0);
end

function value = snormalize(mantissa, exponent)
value = struct('m', mantissa, 'e', exponent);
leading = find(mantissa ~= 0, 1);
if isempty(leading)
    value.m(:) = 0;
    value.e = 0;
    return;
end
[~, shift] = log2(abs(mantissa(leading)));
value.m = pow2(value.m, -shift);
value.e = value.e + shift;
end

function value = sadd(first, second)
if all(first.m == 0), value = second; return; end
if all(second.m == 0), value = first; return; end
if first.e < second.e
    temporary = first; first = second; second = temporary;
end
difference = first.e - second.e;
if difference > 53 .* numel(first.m) + 4
    value = first;
    return;
end
value = snormalize(real_accumulate([first.m, ...
    pow2(second.m, -difference)], numel(first.m)), first.e);
end

function value = snegate(input)
value = input;
value.m = -value.m;
end

function value = ssubtract(first, second)
value = sadd(first, snegate(second));
end

function value = smultiply(first, second)
if all(first.m == 0) || all(second.m == 0)
    value = szero(numel(first.m));
    return;
end
value = snormalize(real_multiply(first.m, second.m, ...
    numel(first.m)), first.e + second.e);
end

function value = smultiply_x(input, factor)
if all(input.m == 0) || all(factor == 0)
    value = szero(numel(input.m));
    return;
end
value = snormalize(real_multiply(input.m, factor, ...
    numel(input.m)), input.e);
end

function value = sdivide_x(input, divisor)
if all(divisor == 0)
    error('swe_field:ExpansionDivide', 'Scaled denominator is zero.');
end
value = snormalize(real_divide(input.m, divisor, ...
    numel(input.m)), input.e);
end

function value = sapprox(input)
if all(input.m == 0), value = 0; return; end
if input.e > 1023
    value = sign(sum(input.m)) .* Inf;
elseif input.e < -1074
    value = sign(sum(input.m)) .* 0;
else
    value = pow2(sum(input.m), input.e);
end
end

function value = xfrom(input, limbs)
value = zeros(1, limbs);
if numel(input)>limbs, error('swe_field:PrecisionLoss','Too many arithmetic components.'); end
value(1:numel(input)) = double(input);
end

function value = xzero(limbs)
value = zeros(1, limbs);
end

function value = xadd(first, second)
value = real_accumulate([first, second], numel(first));
end

function value = xsubtract(first, second)
value = xadd(first, -second);
end

function value = xscale(input, factor)
value = real_multiply(input, xfrom(factor, numel(input)), numel(input));
end

function value = xmultiply(first, second)
value = real_multiply(first, second, numel(first));
end

function value = xdivide(numerator, denominator)
if all(denominator == 0)
    error('swe_field:ExpansionDivide', 'Expansion denominator is zero.');
end
value = real_divide(numerator, denominator, numel(numerator));
end

function value = xsqrt(input)
if sum(input) < 0
    error('swe_field:ExpansionSqrt', 'Negative square-root input.');
end
value = real_sqrt(input, numel(input));
end

function value = expansion_pi(limbs)
value = xsubtract(xscale(arctangent_inverse(5, limbs), 16), ...
    xscale(arctangent_inverse(239, limbs), 4));
end

function value = arctangent_inverse(divisor, limbs)
x = xdivide(xfrom(1, limbs), xfrom(divisor, limbs));
square = xmultiply(x, x);
term = x;
value = x;
iterations = ceil((53 .* limbs + 32) ./ (2 .* log2(divisor))) + 2;
for order = 1:iterations
    term = -xmultiply(term, square);
    value = xadd(value, xdivide(term, ...
        xfrom(2 .* order + 1, limbs)));
end
end

function [sine, cosine] = xsincos(angle, pi_value)
limbs = numel(angle);
half_pi = xscale(pi_value, 0.5);
quadrant = round(sum(angle) ./ (pi ./ 2));
remainder = xsubtract(angle, xscale(half_pi, quadrant));
square = xmultiply(remainder, remainder);
sine_term = remainder;
cosine_term = xfrom(1, limbs);
sine_value = sine_term;
cosine_value = cosine_term;
for order = 1:(18 + 12 .* limbs)
    sine_term = -xdivide(xmultiply(sine_term, square), ...
        xfrom((2 .* order) .* (2 .* order + 1), limbs));
    cosine_term = -xdivide(xmultiply(cosine_term, square), ...
        xfrom((2 .* order - 1) .* (2 .* order), limbs));
    sine_value = xadd(sine_value, sine_term);
    cosine_value = xadd(cosine_value, cosine_term);
end
switch mod(quadrant, 4)
    case 0, sine = sine_value; cosine = cosine_value;
    case 1, sine = cosine_value; cosine = -sine_value;
    case 2, sine = -sine_value; cosine = -cosine_value;
    otherwise, sine = -cosine_value; cosine = sine_value;
end
end

function output = real_multiply(first, second, limbs)
terms = zeros(1, 2 .* limbs .* limbs);
term = 0;
for first_index = 1:limbs
    for second_index = 1:limbs
        [product, residual] = two_product( ...
            first(first_index), second(second_index));
        term = term + 1; terms(term) = product;
        term = term + 1; terms(term) = residual;
    end
end
output = real_accumulate(terms, limbs);
end

function output = real_accumulate(terms, limbs)
output = zeros(1, limbs);
for term = terms
    residual = term;
    for index = 1:limbs
        [output(index), residual] = two_sum(output(index), residual);
    end
end
for pass = 1:2
    for index = 1:(limbs - 1)
        [output(index), output(index + 1)] = ...
            two_sum(output(index), output(index + 1));
    end
end
end

function output = real_divide(numerator, denominator, limbs)
output = zeros(1, limbs);
residual = numerator;
for iteration = 1:limbs
    term = residual(1) ./ denominator(1);
    output = real_accumulate([output, term], limbs);
    residual = real_accumulate([residual, ...
        -real_multiply(denominator, ...
        [term, zeros(1, limbs - 1)], limbs)], limbs);
end
end

function output = real_sqrt(input, limbs)
if all(input == 0), output = zeros(1, limbs); return; end
output = [sqrt(sum(input)), zeros(1, limbs - 1)];
for iteration = 1:(limbs + 2)
    quotient = real_divide(input, output, limbs);
    output = real_accumulate([output, quotient], limbs);
    output = real_multiply(output, ...
        [0.5, zeros(1, limbs - 1)], limbs);
end
end

function [product, error_value] = two_product(first, second)
product = first .* second;
splitter = 134217729;
first_split = splitter .* first;
first_high = first_split - (first_split - first);
first_low = first - first_high;
second_split = splitter .* second;
second_high = second_split - (second_split - second);
second_low = second - second_high;
error_value = ((first_high .* second_high - product) + ...
    first_high .* second_low + first_low .* second_high) + ...
    first_low .* second_low;
end

function [sum_value, error_value] = two_sum(first, second)
sum_value = first + second;
second_virtual = sum_value - first;
first_virtual = sum_value - second_virtual;
error_value = (first - first_virtual) + (second - second_virtual);
end

function value = logical_option(options, name, fallback)
value = fallback;
if isstruct(options) && isfield(options, name) && ~isempty(options.(name))
    value = options.(name);
end
if ~(isscalar(value) && (islogical(value) || isnumeric(value)))
    error('swe_field:Option', 'options.%s must be a logical scalar.', name);
end
value = logical(value);
end
