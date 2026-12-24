function [electric, magnetic, detail] = ...
        swe_field_fp64_scaled_native_points( ...
        Q, N, radius, theta, phi, phys, alpha, options)
%SWE_FIELD_FP64_SCALED_NATIVE_POINTS OpenMP scaled-FP64 point evaluator.
[Q, alpha] = dense_coefficients(Q, N, alpha);
root = fileparts(mfilename('fullpath'));
if exist('OCTAVE_VERSION', 'builtin') ~= 0

    implementation = 'swe_field_fp64_scaled_oct';
else

    implementation = 'swe_field_fp64_scaled_mex';
end
if drd_bor_closed_swe.native('exists', 'backends/native_cpu/fp64_scaled/swe_field_fp64_scaled_native_points.m', implementation, 'file') == 0
    error('swe_field:ScaledBackendMissing', ...
        'Build this backend with build_swe_field_fp64_scaled.');
end
operation = lower(char(option(options, 'operation', 'near')));
farfield = any(strcmp(operation, {'far', 'far_pattern', ...
    'far_at_radius', 'far_grid'}));
payload = dense_precision_payload(options, N);
arguments = {Q, drd_bor_closed_swe.core.swe_field_geometry_input(radius, options, phys), double(theta(:)), double(phi(:)), ...
    double(phys.k), double(phys.eta_0_admit), double(alpha), farfield};
if ~isempty(payload)
    arguments = [arguments, {payload.real_limb, ...
        payload.real_exponent2, payload.imag_limb, ...
        payload.imag_exponent2}]; %#ok<AGROW>
end
started = tic;
[electric, magnetic, er, ere, ei, eie, hr, hre, hi, hie, threads_used] = ...
    drd_bor_closed_swe.native('call', 'backends/native_cpu/fp64_scaled/swe_field_fp64_scaled_native_points.m', implementation, arguments{:});
detail = struct('implementation', ...
    'native_cpu_openmp_scaled_fp64', 'precision', 'fp64_scaled', ...
    'point_count', numel(radius), 'elapsed_seconds', toc(started), ...
    'mantissa_exponent_propagated', true, ...
    'parallel_execution', threads_used>1, 'threads_used',threads_used, ...
    'precision_payload_used', ~isempty(payload), ...
    'E_precision_components', struct('real_components',er,'imag_components',ei, ...
        'real_exponent2',ere,'imag_exponent2',eie,'component_count',1), ...
    'H_precision_components', struct('real_components',hr,'imag_components',hi, ...
        'real_exponent2',hre,'imag_exponent2',hie,'component_count',1), ...
    'scaled_output', struct('format', ...
        'BASE2_SCALED_COMPLEX_FP64', ...
        'E', combine_parts(er, ere, ei, eie), ...
        'H', combine_parts(hr, hre, hi, hie)));
end

function value = combine_parts(real_mantissa, real_exponent, ...
        imag_mantissa, imag_exponent)
real_exponent = double(real_exponent);
imag_exponent = double(imag_exponent);
exponent = max(real_exponent, imag_exponent);
real_part = shifted(real_mantissa, real_exponent - exponent);
imag_part = shifted(imag_mantissa, imag_exponent - exponent);
mantissa = complex(real_part, imag_part);
active = mantissa ~= 0;
shift = zeros(size(exponent));
if any(active(:))
    [~, shift(active)] = log2(abs(mantissa(active)));
    mantissa(active) = mantissa(active) .* pow2(1, -shift(active));
    exponent(active) = exponent(active) + shift(active);
end
exponent(~active) = 0;
value = struct('mantissa', mantissa, 'exponent2', exponent);
end

function value = shifted(mantissa, exponent)
value = zeros(size(mantissa));
active = mantissa ~= 0 & exponent >= -1074;
if any(active(:))
    value(active) = mantissa(active) .* ...
        pow2(1, max(exponent(active), -1074));
end
end

function dense = dense_precision_payload(options, N)
dense = [];
if ~isstruct(options) || ~isfield(options, 'Q_precision') || ...
        isempty(options.Q_precision)
    return;
end
payload = options.Q_precision;
required = {'format_id', 'precision', 'component_count', ...
    'order_N', 'm_values', 'Q1', 'Q2'};
if ~isstruct(payload) || ~isscalar(payload) || ...
        ~all(isfield(payload, required)) || ...
        ~strcmp(char(payload.format_id), ...
            'drd_hansen_q_binary_limb_v1') || ...
        ~strcmp(lower(strtrim(char(payload.precision))), ...
            'fp64_scaled') || double(payload.component_count) ~= 1 || ...
        double(payload.order_N) ~= N
    error('swe_field:PrecisionPayload', ...
        'The scaled Hansen-Q payload does not match this evaluation.');
end
m_values = reshape(double(payload.m_values), 1, []);
if numel(unique(m_values)) ~= numel(m_values) || ...
        any(m_values ~= round(m_values)) || any(abs(m_values) > N)
    error('swe_field:PrecisionPayload', ...
        'The scaled Hansen-Q payload contains invalid m modes.');
end
dense = struct( ...
    'real_limb', zeros(2, 2*N + 1, N), ...
    'real_exponent2', zeros(2, 2*N + 1, N, 'int64'), ...
    'imag_limb', zeros(2, 2*N + 1, N), ...
    'imag_exponent2', zeros(2, 2*N + 1, N, 'int64'));
families = {'Q1', 'Q2'};
for family_index = 1:2
    source = payload.(families{family_index});
    for mode_index = 1:numel(m_values)
        row = m_values(mode_index) + N + 1;
        dense.real_limb(family_index, row, :) = ...
            reshape(source.real_limb(mode_index, :, 1), [1, 1, N]);
        dense.imag_limb(family_index, row, :) = ...
            reshape(source.imag_limb(mode_index, :, 1), [1, 1, N]);
        dense.real_exponent2(family_index, row, :) = ...
            reshape(source.real_exponent2(mode_index, :, 1), [1, 1, N]);
        dense.imag_exponent2(family_index, row, :) = ...
            reshape(source.imag_exponent2(mode_index, :, 1), [1, 1, N]);
    end
end
end

function [Q, alpha] = dense_coefficients(Q, N, alpha)
if isnumeric(Q)
    Q = complex(double(Q));
    return;
end
required = {'N', 'm', 'start_degree', 'end_degree', 'offsets', ...
    'q1_scaled', 'q2_scaled'};
if ~isstruct(Q) || ~all(isfield(Q, required)) || double(Q.N) ~= N
    error('swe_field:SparseModel', ...
        'The sparse Hansen coefficient structure is incomplete.');
end
alpha = drd_bor_closed_swe.core.swe_field_alpha(N);
Q1 = complex(zeros(2*N + 1, N));
Q2 = complex(zeros(2*N + 1, N));
for index = 1:numel(Q.m)
    m = double(Q.m(index));
    degrees = double(Q.start_degree(index)):double(Q.end_degree(index));
    slots = double(Q.offsets(index)) + (1:numel(degrees));
    row = m + N + 1;
    Q1(row, degrees) = Q.q1_scaled(slots).' ./ alpha(row, degrees);
    Q2(row, degrees) = Q.q2_scaled(slots).' ./ alpha(row, degrees);
end
dense = complex(zeros(2, 2*N + 1, N));
dense(1, :, :) = reshape(Q1, 1, 2*N + 1, N);
dense(2, :, :) = reshape(Q2, 1, 2*N + 1, N);
Q = dense;
end

function value = option(input, name, fallback)
value = fallback;
if isstruct(input) && isfield(input, name) && ~isempty(input.(name))
    value = input.(name);
end
end
