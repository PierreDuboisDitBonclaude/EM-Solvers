function [electric, magnetic, detail] = swe_field_cuda_precision_core( ...
        Q, N, radius, theta, phi, phys, alpha, options, precision)
%SWE_FIELD_CUDA_PRECISION_CORE Shared scaled/DD/QD CUDA Hansen evaluator.
[Q, alpha, sparse_input] = dense_coefficients(Q, N, alpha);
solver_root = fileparts(fileparts(mfilename('fullpath')));
cuda_root = drd_boc_closed_swe.resource_path(solver_root, 'backends', 'cuda');
if exist('OCTAVE_VERSION', 'builtin') ~= 0
    binary_root = drd_boc_closed_swe.resource_path(cuda_root, 'bin', 'octave');
else
    binary_root = drd_boc_closed_swe.resource_path(cuda_root, 'bin', 'matlab');
end

implementation = 'swe_field_cuda_precision_mex';
library = drd_boc_closed_swe.resource_path(cuda_root, 'bin', ...
    'swe_field_cuda_precision_backend.dll');
if drd_boc_closed_swe.native('exists', 'core/swe_field_cuda_precision_core.m', implementation, 'file') == 0 || drd_boc_closed_swe.native('exists', 'core/swe_field_cuda_precision_core.m', library, 'file') ~= 2
    error('swe_field:CUDABackendMissing', ...
        ['Build the solver-local precision backend with ', ...
         'build_swe_field_cuda_precision.']);
end
operation = lower(strtrim(char(option(options, 'operation', 'near'))));
farfield = any(strcmp(operation, ...
    {'far', 'far_pattern', 'far_at_radius', 'far_grid'}));
precision_code = code_for_precision(precision);
payload = dense_precision_payload(options, N, precision, precision_code);
arguments = {library, Q, drd_boc_closed_swe.core.swe_field_geometry_input(radius, options, phys), double(theta(:)), ...
    double(phi(:)), abi_preview(phys.k), abi_preview(phys.eta_0_admit), ...
    logical(farfield), precision_code};
if ~isempty(payload)
    arguments = [arguments, {payload.real_limb, ...
        payload.real_exponent2, payload.imag_limb, ...
        payload.imag_exponent2}]; %#ok<AGROW>
end
started = tic;
[electric, magnetic, er, ei, hr, hi, ere, eie, hre, hie, timing] = ...
    drd_boc_closed_swe.native('call', 'core/swe_field_cuda_precision_core.m', implementation, arguments{:});
detail = struct('implementation', 'native_cuda_scaled_hansen', ...
    'backend', 'cuda', 'precision', precision, ...
    'point_count', numel(radius), 'kernel_seconds', timing(1), ...
    'elapsed_seconds', toc(started), ...
    'mantissa_exponent_propagated', true, ...
    'parallel_execution', true, ...
    'sparse_input_expanded', sparse_input, ...
    'precision_payload_used', ~isempty(payload));
if strcmp(precision, 'fp64_scaled')
    detail.scaled_output = struct( ...
        'format', 'BASE2_SCALED_COMPLEX_FP64', ...
        'E', combine_scaled(er(:, 1:3), ere, ei(:, 1:3), eie), ...
        'H', combine_scaled(hr(:, 1:3), hre, hi(:, 1:3), hie));
end
    detail.E_precision_components = expansion_payload( ...
        er, ei, ere, eie, numel(radius), precision_code);
    detail.H_precision_components = expansion_payload( ...
        hr, hi, hre, hie, numel(radius), precision_code);
end

function value=abi_preview(value)
% These legacy ABI scalars are not physical inputs in the v3 packed wire.
% The actual values are decoded from the exact geometry/physics planes.
value=double(value);
if ~isscalar(value) || ~isfinite(value) || value<=0, value=1; end
end

function value = combine_scaled(real_mantissa, real_exponent, ...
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

function payload = expansion_payload(real_part, imag_part, ...
        real_exponent, imag_exponent, count, limbs)
payload = struct('real_components', reshape( ...
    real_part(:, 1:(3 .* limbs)), [count, 3, limbs]), ...
    'imag_components', reshape( ...
    imag_part(:, 1:(3 .* limbs)), [count, 3, limbs]), ...
    'real_exponent2', int64(real_exponent), ...
    'imag_exponent2', int64(imag_exponent), ...
    'component_count', limbs);
end

function dense = dense_precision_payload(options, N, precision, limbs)
dense = [];
if ~isstruct(options) || ~isfield(options, 'Q_precision') || ...
        isempty(options.Q_precision)
    return;
end
payload = options.Q_precision;
required = {'format_id', 'precision', 'component_count', 'order_N', ...
    'm_values', 'Q1', 'Q2'};
if ~isstruct(payload) || ~isscalar(payload) || ...
        ~all(isfield(payload, required)) || ...
        ~strcmp(char(payload.format_id), 'drd_hansen_q_binary_limb_v1') || ...
        ~strcmp(lower(strtrim(char(payload.precision))), precision) || ...
        double(payload.component_count) ~= limbs || ...
        double(payload.order_N) ~= N
    error('swe_field:PrecisionPayload', ...
        'The Hansen-Q precision payload does not match this evaluation.');
end
m_values = reshape(double(payload.m_values), 1, []);
dense = struct( ...
    'real_limb', zeros(2, 2 .* N + 1, N, limbs), ...
    'real_exponent2', zeros(2, 2 .* N + 1, N, limbs, 'int64'), ...
    'imag_limb', zeros(2, 2 .* N + 1, N, limbs), ...
    'imag_exponent2', zeros(2, 2 .* N + 1, N, limbs, 'int64'));
families = {'Q1', 'Q2'};
for family = 1:2
    source = payload.(families{family});
    for mode = 1:numel(m_values)
        row = m_values(mode) + N + 1;
        dense.real_limb(family, row, :, :) = reshape( ...
            source.real_limb(mode, :, :), [1, 1, N, limbs]);
        dense.real_exponent2(family, row, :, :) = reshape( ...
            source.real_exponent2(mode, :, :), [1, 1, N, limbs]);
        dense.imag_limb(family, row, :, :) = reshape( ...
            source.imag_limb(mode, :, :), [1, 1, N, limbs]);
        dense.imag_exponent2(family, row, :, :) = reshape( ...
            source.imag_exponent2(mode, :, :), [1, 1, N, limbs]);
    end
end
end

function [Q, alpha, sparse_input] = dense_coefficients(Q, N, alpha)
sparse_input = ~isnumeric(Q);
if ~sparse_input
    Q = complex(double(Q));
    return;
end
required = {'N', 'm', 'start_degree', 'end_degree', 'offsets', ...
    'q1_scaled', 'q2_scaled'};
if ~isstruct(Q) || ~all(isfield(Q, required)) || double(Q.N) ~= N
    error('swe_field:SparseModel', ...
        'The sparse Hansen coefficient structure is incomplete.');
end
alpha = drd_boc_closed_swe.core.swe_field_alpha(N);
Q1 = complex(zeros(2 .* N + 1, N));
Q2 = complex(zeros(2 .* N + 1, N));
for index = 1:numel(Q.m)
    m = double(Q.m(index));
    degrees = double(Q.start_degree(index)):double(Q.end_degree(index));
    slots = double(Q.offsets(index)) + (1:numel(degrees));
    row = m + N + 1;
    Q1(row, degrees) = Q.q1_scaled(slots).' ./ alpha(row, degrees);
    Q2(row, degrees) = Q.q2_scaled(slots).' ./ alpha(row, degrees);
end
dense = complex(zeros(2, 2 .* N + 1, N));
dense(1, :, :) = reshape(Q1, 1, 2 .* N + 1, N);
dense(2, :, :) = reshape(Q2, 1, 2 .* N + 1, N);
Q = dense;
end

function value = code_for_precision(precision)
switch precision
    case 'fp64_scaled', value = 1;
    case 'double_double', value = 2;
    case 'quad_double', value = 4;
    otherwise
        error('swe_field:CUDAPrecision', ...
            'CUDA precision %s is not implemented.', precision);
end
end

function value = option(input, name, fallback)
value = fallback;
if isstruct(input) && isfield(input, name) && ~isempty(input.(name))
    value = input.(name);
end
end
