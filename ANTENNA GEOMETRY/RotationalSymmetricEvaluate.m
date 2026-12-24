function [z_m, dz_drho, details] = RotationalSymmetricEvaluate(reflector, rho_m)
%ROTATIONALSYMMETRICEVALUATE Evaluate z(rho) and its analytic slope.
%   Returned z coordinates are relative to the reflector reference mode.

if nargin ~= 2 || ~isstruct(reflector) || ~isscalar(reflector)
    error('RotationalSymmetricEvaluate:Arguments', ...
        'Expected one reflector struct and numeric radial coordinates.');
end
if ~isnumeric(rho_m) || any(~isfinite(rho_m(:))) || any(rho_m(:) < 0)
    error('RotationalSymmetricEvaluate:Radius', ...
        'rho_m must contain finite nonnegative radial coordinates.');
end

[z_raw, dz_drho] = evaluate_raw(reflector.profile, double(rho_m));
[reference_z, reference_rho, reference_label] = reference_height(reflector);
z_m = z_raw - reference_z;

details = struct();
details.reference_mode = reflector.reference.mode;
details.reference_label = reference_label;
details.reference_rho_m = reference_rho;
details.reference_raw_z_m = reference_z;
end

function [z, slope] = evaluate_raw(profile, rho)
switch profile.kind
    case 'conic_surface'
        radius = profile.radius_of_curvature_m;
        conic_constant = profile.conic_constant;
        radicand = 1 - (1 + conic_constant) .* (rho ./ radius).^2;
        tolerance = 1e-13 * max(1, max(abs(radicand(:))));
        if any(radicand(:) < -tolerance)
            error('RotationalSymmetricEvaluate:ConicDomain', ...
                'The requested radius lies outside the real conic branch.');
        end
        root = sqrt(max(radicand, 0));
        denominator = radius .* (1 + root);
        z = rho.^2 ./ denominator;
        if any(root(:) <= eps)
            error('RotationalSymmetricEvaluate:ConicSlope', ...
                'The conic slope is singular at the requested radius.');
        end
        slope = rho ./ (radius .* root);
    case 'revolved_conic_arc'
        [z, slope] = evaluate_arc(profile, rho);
    case 'polynomial'
        normalized_radius = rho ./ profile.normalization_radius_m;
        [z, slope_u] = power_series(profile.coefficients_m, normalized_radius);
        slope = slope_u ./ profile.normalization_radius_m;
    case 'zernike_m0'
        normalized_radius = rho ./ profile.normalization_radius_m;
        z = zeros(size(rho));
        slope_u = zeros(size(rho));
        for index = 1:numel(profile.radial_orders)
            [radial, derivative] = zernike_radial_m0( ...
                profile.radial_orders(index), normalized_radius);
            z = z + profile.mode_amplitudes_m(index) .* radial;
            slope_u = slope_u + profile.mode_amplitudes_m(index) .* derivative;
        end
        slope = slope_u ./ profile.normalization_radius_m;
    case 'plane'
        z = profile.offset_m * ones(size(rho));
        slope = zeros(size(rho));
    otherwise
        error('RotationalSymmetricEvaluate:ProfileKind', ...
            'Unsupported profile kind: %s.', profile.kind);
end
end

function [z, slope] = evaluate_arc(profile, rho)
[rho_start, ~] = arc_coordinates(profile, profile.parameter_start);
[rho_end, ~] = arc_coordinates(profile, profile.parameter_end);
rho_min = min(rho_start, rho_end);
rho_max = max(rho_start, rho_end);
tolerance = 2e-12 * max(1, max(abs([rho_min, rho_max])));
if any(rho(:) < rho_min - tolerance) || any(rho(:) > rho_max + tolerance)
    error('RotationalSymmetricEvaluate:ArcDomain', ...
        'Requested radius lies outside the selected revolved conic arc.');
end

target = min(max(rho, rho_min), rho_max);
parameter = analytic_arc_parameter(profile, target, rho_start, rho_end);
[~, z, drho, dz] = arc_coordinates(profile, parameter);
if any(abs(drho(:)) <= 10 * eps(max(1, max(abs(drho(:))))))
    error('RotationalSymmetricEvaluate:ArcSlope', ...
        'The selected conic arc is not single-valued at this radius.');
end
slope = dz ./ drho;
end

function parameter = analytic_arc_parameter(profile, target, rho_start, rho_end)
% Invert the selected monotone conic arc without iterative root finding.
shape = size(target);
target = target(:);
start_value = profile.parameter_start;
end_value = profile.parameter_end;
expected = start_value + (target - rho_start) .* ...
    ((end_value - start_value) ./ (rho_end - rho_start));

alpha = profile.rotation_deg * pi / 180;
ca = cos(alpha); sa = sin(alpha);
x = target - profile.center_rho_z_m(1);
switch profile.conic_type
    case 'ellipse'
        a = profile.semi_axes_m(1); b = profile.semi_axes_m(2);
        cosine_coefficient = ca .* a;
        sine_coefficient = -sa .* b;
        amplitude = hypot(cosine_coefficient, sine_coefficient);
        phase = atan2(sine_coefficient, cosine_coefficient);
        ratio = x ./ amplitude;
        ratio_tolerance = 256 .* eps(max(1, max(abs(ratio))));
        if any(abs(ratio) > 1 + ratio_tolerance)
            error('RotationalSymmetricEvaluate:ArcInverse', ...
                'Ellipse radius lies outside the analytic inverse domain.');
        end
        angle = acos(min(max(ratio, -1), 1));
        candidates = [phase + angle, phase - angle];
        candidates = nearest_periodic_images(candidates, expected);

    case 'parabola'
        f = profile.focal_length_m;
        quadratic = -f .* sa;
        linear = 2 .* f .* ca;
        coefficient_scale = max(1, max(abs([quadratic, linear])));
        if abs(quadratic) <= 128 .* eps(coefficient_scale)
            if abs(linear) <= 128 .* eps(coefficient_scale)
                error('RotationalSymmetricEvaluate:ArcInverse', ...
                    'Parabola radius is independent of its parameter.');
            end
            candidates = x ./ linear;
        else
            discriminant = linear.^2 + 4 .* quadratic .* x;
            root = nonnegative_sqrt(discriminant, 'parabola');
            direction = sign(linear);
            if direction == 0, direction = 1; end
            stable_term = -0.5 .* (linear + direction .* root);
            first = stable_term ./ quadratic;
            second = -x ./ stable_term;
            singular = abs(stable_term) <= realmin;
            first(singular) = (-linear + root(singular)) ./ (2 .* quadratic);
            second(singular) = (-linear - root(singular)) ./ (2 .* quadratic);
            candidates = [first, second];
        end

    case 'hyperbola'
        a = profile.semi_axes_m(1); b = profile.semi_axes_m(2);
        cosine_coefficient = ca .* profile.branch_sign .* a;
        sine_coefficient = -sa .* b;
        leading = cosine_coefficient + sine_coefficient;
        constant = cosine_coefficient - sine_coefficient;
        coefficient_scale = max(1, max(abs([leading, constant])));
        if abs(leading) <= 128 .* eps(coefficient_scale)
            exponential = constant ./ (2 .* x);
            candidates = logarithm_of_positive(exponential);
        else
            reduced_discriminant = x.^2 - leading .* constant;
            root = nonnegative_sqrt(reduced_discriminant, 'hyperbola');
            direction = sign(x);
            direction(direction == 0) = 1;
            stable_term = x + direction .* root;
            first_exponential = stable_term ./ leading;
            second_exponential = constant ./ stable_term;
            singular = abs(stable_term) <= realmin;
            first_exponential(singular) = ...
                (x(singular) + root(singular)) ./ leading;
            second_exponential(singular) = ...
                (x(singular) - root(singular)) ./ leading;
            candidates = [logarithm_of_positive(first_exponential), ...
                logarithm_of_positive(second_exponential)];
        end
    otherwise
        error('RotationalSymmetricEvaluate:ArcInverse', ...
            'Unsupported analytic conic inverse: %s.', profile.conic_type);
end

parameter = select_arc_candidate(candidates, expected, start_value, end_value);
parameter = reshape(parameter, shape);
rho_check = arc_coordinates(profile, parameter);
residual_scale = max(1, max(abs([target; rho_check(:)])));
if any(abs(rho_check(:) - target) > 2048 .* eps(residual_scale))
    error('RotationalSymmetricEvaluate:ArcInverse', ...
        'Analytic conic inversion did not reproduce the requested radius.');
end
end

function candidates = nearest_periodic_images(candidates, expected)
period = 2 .* pi;
for index = 1:size(candidates, 2)
    candidates(:,index) = candidates(:,index) + period .* ...
        round((expected - candidates(:,index)) ./ period);
end
end

function root = nonnegative_sqrt(value, conic_name)
scale = max(1, max(abs(value)));
tolerance = 512 .* eps(scale);
if any(value < -tolerance)
    error('RotationalSymmetricEvaluate:ArcInverse', ...
        '%s radius produces a negative analytic discriminant.', conic_name);
end
root = sqrt(max(value, 0));
end

function value = logarithm_of_positive(exponential)
value = nan(size(exponential));
valid = isfinite(exponential) & exponential > 0;
value(valid) = log(exponential(valid));
end

function selected = select_arc_candidate(candidates, expected, start_value, end_value)
if isvector(candidates) && size(candidates, 1) == 1 && numel(expected) > 1
    candidates = candidates(:);
end
if size(candidates, 1) ~= numel(expected)
    candidates = reshape(candidates, numel(expected), []);
end
lower = min(start_value, end_value);
upper = max(start_value, end_value);
tolerance = 512 .* eps(max(1, max(abs([lower, upper]))));
valid = isfinite(candidates) & candidates >= lower - tolerance & ...
    candidates <= upper + tolerance;
distance = abs(candidates - expected);
distance(~valid) = inf;
[best_distance, column] = min(distance, [], 2);
if any(~isfinite(best_distance))
    error('RotationalSymmetricEvaluate:ArcInverse', ...
        'No analytic inverse lies on the selected monotone conic arc.');
end
row = (1:numel(expected)).';
selected = candidates(sub2ind(size(candidates), row, column));
selected = min(max(selected, lower), upper);
end

function [rho, z, drho, dz] = arc_coordinates(profile, parameter)
alpha = profile.rotation_deg * pi / 180;
ca = cos(alpha); sa = sin(alpha);
center = profile.center_rho_z_m;
switch profile.conic_type
    case 'ellipse'
        a = profile.semi_axes_m(1); b = profile.semi_axes_m(2);
        u = a * cos(parameter); v = b * sin(parameter);
        du = -a * sin(parameter); dv = b * cos(parameter);
    case 'hyperbola'
        a = profile.semi_axes_m(1); b = profile.semi_axes_m(2);
        u = profile.branch_sign * a * cosh(parameter);
        v = b * sinh(parameter);
        du = profile.branch_sign * a * sinh(parameter);
        dv = b * cosh(parameter);
    case 'parabola'
        f = profile.focal_length_m;
        u = 2 * f * parameter;
        v = f * parameter.^2;
        du = 2 * f * ones(size(parameter));
        dv = 2 * f * parameter;
end
rho = center(1) + ca .* u - sa .* v;
z = center(2) + sa .* u + ca .* v;
drho = ca .* du - sa .* dv;
dz = sa .* du + ca .* dv;
end

function [reference_z, reference_rho, label] = reference_height(reflector)
profile = reflector.profile;
rim = reflector.rim;
mode = reflector.reference.mode;
switch mode
    case 'vertex'
        if strcmp(profile.kind, 'revolved_conic_arc')
            reference_rho = arc_coordinates(profile, profile.parameter_start);
        else
            reference_rho = 0;
        end
        reference_z = evaluate_raw(profile, reference_rho);
        label = 'axis plane through the profile vertex';
    case 'inner_rim'
        reference_rho = rim.inner.radius_m;
        reference_z = evaluate_raw(profile, reference_rho);
        label = 'axis plane through the centered inner rim';
    case 'outer_rim'
        reference_rho = rim.outer.semi_axes_m(1);
        reference_z = evaluate_raw(profile, reference_rho);
        label = 'axis plane through the centered circular outer rim';
    case {'focus_near', 'focus_far'}
        radius = profile.radius_of_curvature_m;
        eccentricity = sqrt(max(0, -profile.conic_constant));
        if strcmp(mode, 'focus_near')
            reference_z = radius / (1 + eccentricity);
            label = 'near axial focus';
        else
            reference_z = radius / (1 - eccentricity);
            label = 'far axial focus';
        end
        reference_rho = 0;
    otherwise
        error('RotationalSymmetricEvaluate:Reference', ...
            'Unsupported reference mode: %s.', mode);
end
end

function [value, derivative] = power_series(coefficients, x)
value = zeros(size(x));
derivative = zeros(size(x));
for index = numel(coefficients):-1:2
    derivative = derivative .* x + (index - 1) * coefficients(index);
end
for index = numel(coefficients):-1:1
    value = value .* x + coefficients(index);
end
end

function [radial, derivative] = zernike_radial_m0(order, radius)
radial = zeros(size(radius));
derivative = zeros(size(radius));
half_order = order / 2;
for s = 0:half_order
    power = order - 2 * s;
    log_coefficient = gammaln(order - s + 1) - gammaln(s + 1) - ...
        2 * gammaln(half_order - s + 1);
    coefficient = (-1)^s * exp(log_coefficient);
    radial = radial + coefficient .* radius.^power;
    if power > 0
        derivative = derivative + coefficient * power .* radius.^(power - 1);
    end
end
end
