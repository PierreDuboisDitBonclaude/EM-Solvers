function [state, info] = swe_prepared_cuda_prepare(model, options)
%SWE_PREPARED_CUDA_PREPARE Build a reusable CUDA Hansen execution state.
%   VARIANT is sparse_m, sparse_m_farfield, horizontal_band, catalog_base,
%   catalog_invariants, catalog_radial_precomputed,
%   catalog_coefficient_prepared or catalog_coefficient_reuse.

if nargin < 2 || isempty(options), options = struct(); end
if ~isstruct(model) || ~isfield(model, 'Q') || ...
        ~isfield(model, 'order_N')
    error('swe_prepared_cuda:Model', ...
        'A standalone Hansen SWE model is required.');
end
N = double(model.order_N);
variant = lower(strtrim(char(option(options, ...
    'prepared_variant', 'sparse_m'))));
started = tic;
catalog_variants = {'catalog_base', 'catalog_invariants', ...
    'catalog_radial_precomputed', 'catalog_coefficient_prepared', ...
    'catalog_coefficient_reuse'};
if any(strcmp(variant, {'sparse_m', 'sparse_m_farfield'}))
    payload = pack_sparse(model.Q, N);
    kind = 'sparse_m';
elseif strcmp(variant, 'horizontal_band')
    maximum_m = option(options, 'maximum_m', []);
    payload = pack_horizontal(model.Q, N, maximum_m);
    kind = 'horizontal_band';
elseif any(strcmp(variant, catalog_variants))
    denseQ=dense_hansen(model.Q,N);
    kernelN=N;
    if N==1
        % Preserve the singleton degree in the 3-D catalog kernel ABI.
        kernelN=2;padded=complex(zeros(2,5,2));padded(:,2:4,1)=denseQ;denseQ=padded;
    end
    payload = struct('Q', denseQ, ...
        'alpha', hansen_alpha(kernelN), 'catalog', universal_catalog(kernelN));
    kind = 'catalog';
else
    error('swe_prepared_cuda:Variant', ...
        'Unknown prepared_variant: %s.', variant);
end
state = struct( ...
    'format_id', 'drd_swe_prepared_cuda', ...
    'schema_version', 1, 'variant', variant, 'kind', kind, ...
    'N', N, 'precision', 'fp64', ...
    'coefficient_normalization', ...
        'Hansen power-normalized Q_smn; alpha may be pre-multiplied', ...
    'time_convention', 'exp(-j*omega*t)', ...
    'payload', payload, 'prepared_seconds', toc(started));
save_file = option(options, 'save_file', '');
if ~isempty(save_file)
    save_file = char(save_file);
    prepared_state = state; %#ok<NASGU>
    save(save_file, 'prepared_state', '-mat');
end
info = struct('variant', variant, 'kind', kind, 'N', N, ...
    'prepared_seconds', state.prepared_seconds, ...
    'stored_to_file', ~isempty(save_file), 'save_file', save_file);
end

function modes = pack_sparse(Q, N)
if is_sparse(Q)
    modes = Q;
    validate_sparse(modes, N);
    return;
end
Q = dense_hansen(Q, N);
active = reshape(any(any(Q ~= 0, 1), 3), 2*N + 1, 1);
m_values = find(active) - (N + 1);
q1 = complex(zeros(N, numel(m_values)));
q2 = complex(zeros(N, numel(m_values)));
for index = 1:numel(m_values)
    row = m_values(index) + N + 1;
    q1(:, index) = reshape(Q(1, row, :), N, 1);
    q2(:, index) = reshape(Q(2, row, :), N, 1);
end
modes = sparse_modes(N, m_values, q1, q2);
end

function modes = sparse_modes(N, m_values, q1, q2)
m_values = double(m_values(:));
keep = false(numel(m_values), 1);
last_degree = zeros(numel(m_values), 1);
for index = 1:numel(m_values)
    last = find(q1(:, index) ~= 0 | q2(:, index) ~= 0, 1, 'last');
    if ~isempty(last), keep(index) = true; last_degree(index) = last; end
end
m_values = m_values(keep); q1 = q1(:, keep); q2 = q2(:, keep);
last_degree = last_degree(keep);
start_degree = max(1, abs(m_values));
lengths = last_degree - start_degree + 1;
offsets = [0; cumsum(lengths)];
slots = offsets(end);
q1_scaled = complex(zeros(slots, 1));
q2_scaled = complex(zeros(slots, 1));
recurrence_a = zeros(slots, 1);
recurrence_b = zeros(slots, 1);
for index = 1:numel(m_values)
    n = (start_degree(index):last_degree(index)).';
    destination = offsets(index) + (1:numel(n));
    alpha = 1 ./ sqrt(2*pi*n.*(n + 1));
    if m_values(index) > 0, alpha = alpha .* (-1)^m_values(index); end
    q1_scaled(destination) = alpha .* q1(n, index);
    q2_scaled(destination) = alpha .* q2(n, index);
    usable = n >= abs(m_values(index)) + 2;
    if any(usable)
        nn = n(usable); mm = abs(m_values(index));
        denominator = nn.^2 - mm.^2;
        recurrence_a(destination(usable)) = ...
            sqrt((4*nn.^2 - 1) ./ denominator);
        recurrence_b(destination(usable)) = sqrt( ...
            ((2*nn + 1).*((nn - 1).^2 - mm.^2)) ./ ...
            ((2*nn - 3).*denominator));
    end
end
modes = struct('format', 'SWE_SPARSE_M_FP64', 'version', 1, ...
    'N', N, 'm', m_values, 'start_degree', start_degree, ...
    'end_degree', last_degree, 'offsets', offsets, ...
    'q1_scaled', q1_scaled, 'q2_scaled', q2_scaled, ...
    'recurrence_a', recurrence_a, 'recurrence_b', recurrence_b, ...
    'active_m_count', numel(m_values), 'packed_degree_slots', slots, ...
    'precision', 'FP64', 'alpha_prepared', true, ...
    'bytes', 48*slots + 8*numel(m_values) + 8*(numel(m_values) + 1));
end

function modes = pack_horizontal(Q, N, maximum_m)
if isempty(maximum_m)
    if is_sparse(Q)
        if isempty(Q.m), maximum_m = 0; else, maximum_m = max(abs(Q.m)); end
    else
        dense = dense_hansen(Q, N);
        occupied = reshape(any(any(dense ~= 0, 1), 3), 2*N + 1, 1);
        signed_m = find(occupied) - (N + 1);
        if isempty(signed_m), maximum_m = 0; else, maximum_m = max(abs(signed_m)); end
    end
end
maximum_m = double(maximum_m);
if ~isscalar(maximum_m) || maximum_m < 0 || maximum_m > N || ...
        maximum_m ~= round(maximum_m)
    error('swe_prepared_cuda:MaximumM', ...
        'maximum_m must be an integer in [0,N].');
end
stride = maximum_m + 1;
q1_positive = complex(zeros(N, stride));
q2_positive = complex(zeros(N, stride));
q1_negative = complex(zeros(N, stride));
q2_negative = complex(zeros(N, stride));
if is_sparse(Q)
    validate_sparse(Q, N);
    if any(abs(Q.m) > maximum_m)
        error('swe_prepared_cuda:MaximumM', ...
            'maximum_m excludes stored sparse modes.');
    end
    for index = 1:numel(Q.m)
        m = Q.m(index);
        n = (Q.start_degree(index):Q.end_degree(index)).';
        source = Q.offsets(index) + (1:numel(n));
        column = abs(m) + 1;
        if m >= 0
            q1_positive(n, column) = Q.q1_scaled(source);
            q2_positive(n, column) = Q.q2_scaled(source);
        else
            q1_negative(n, column) = Q.q1_scaled(source);
            q2_negative(n, column) = Q.q2_scaled(source);
        end
    end
else
    dense = dense_hansen(Q, N);
    alpha = hansen_alpha(N);
    for m = 0:maximum_m
        n = max(1, m):N;
        q1_positive(n, m + 1) = transpose(alpha(N + 1 + m, n) .* ...
            reshape(dense(1, N + 1 + m, n), 1, []));
        q2_positive(n, m + 1) = transpose(alpha(N + 1 + m, n) .* ...
            reshape(dense(2, N + 1 + m, n), 1, []));
        if m > 0
            q1_negative(n, m + 1) = transpose(alpha(N + 1 - m, n) .* ...
                reshape(dense(1, N + 1 - m, n), 1, []));
            q2_negative(n, m + 1) = transpose(alpha(N + 1 - m, n) .* ...
                reshape(dense(2, N + 1 - m, n), 1, []));
        end
    end
end
catalog = horizontal_catalog(N, maximum_m);
slots = N*stride;
recurrence_c = reshape(catalog.recurrence_c, stride, N).';
recurrence_d = reshape(catalog.recurrence_d, stride, N).';
derivative_b = reshape(catalog.derivative_b, stride, N).';
modes = struct('format', 'SWE_HORIZONTAL_BAND_OPTIMIZED_FP64', ...
    'version', 1, 'N', N, 'maximum_m', maximum_m, ...
    'q1_positive', q1_positive(:), 'q2_positive', q2_positive(:), ...
    'q1_negative', q1_negative(:), 'q2_negative', q2_negative(:), ...
    'log2_diagonal', catalog.log2_diagonal, ...
    'recurrence_c', recurrence_c(:), ...
    'recurrence_d', recurrence_d(:), ...
    'derivative_b', derivative_b(:), ...
    'vertical_a_m', catalog.vertical_a_m, ...
    'vertical_b_m', catalog.vertical_b_m, ...
    'vertical_a_upper', catalog.vertical_a_upper, ...
    'vertical_b_upper', catalog.vertical_b_upper, ...
    'coefficient_slots', slots, 'precision', 'FP64', ...
    'bytes', 64*slots + catalog.bytes);
end

function catalog = horizontal_catalog(N, maximum_m)
stride = maximum_m + 1;
highest = min(N, maximum_m + 1);
log2_diagonal = zeros(highest + 1, 1);
current = -0.5; log2_diagonal(1) = current;
for m = 1:highest
    current = current + 0.5*log2((2*m + 1)/(2*m));
    log2_diagonal(m + 1) = current;
end
recurrence_c = zeros(stride, N);
recurrence_d = zeros(stride, N);
derivative_b = zeros(stride, N);
for n = 1:N
    derivative_b(1, n) = sqrt(n*(n + 1));
    m = (1:min(maximum_m, n)).';
    if isempty(m), continue; end
    lower = sqrt((n + m).*(n - m + 1));
    upper = sqrt((n - m).*(n + m + 1));
    recurrence_c(m + 1, n) = 2*m ./ lower;
    recurrence_d(m + 1, n) = upper ./ lower;
    derivative_b(m + 1, n) = lower;
end
[a0, b0] = vertical_factors(N, maximum_m);
if maximum_m < N
    [a1, b1] = vertical_factors(N, maximum_m + 1);
else
    a1 = zeros(N + 1, 1); b1 = zeros(N + 1, 1);
end
catalog = struct('log2_diagonal', log2_diagonal, ...
    'recurrence_c', recurrence_c(:), 'recurrence_d', recurrence_d(:), ...
    'derivative_b', derivative_b(:), 'vertical_a_m', a0, ...
    'vertical_b_m', b0, 'vertical_a_upper', a1, ...
    'vertical_b_upper', b1, ...
    'bytes', 8*(numel(log2_diagonal) + 3*N*stride + 4*(N + 1)));
end

function [a, b] = vertical_factors(N, m)
a = zeros(N + 1, 1); b = zeros(N + 1, 1);
for n = m + 2:N
    a(n + 1) = sqrt((4*n*n - 1)/(n*n - m*m));
    b(n + 1) = sqrt(((2*n + 1)*((n - 1)^2 - m*m)) / ...
        ((2*n - 3)*(n*n - m*m)));
end
end

function catalog = universal_catalog(N)
value_count = N*(N + 3)/2;
a = zeros(value_count, 1); b = zeros(value_count, 1); cursor = 1;
for n = 1:N
    m = (0:n).'; segment = cursor:cursor + n; usable = m <= n - 2;
    if any(usable)
        mm = m(usable); denominator = n*n - mm.^2;
        a(segment(usable)) = sqrt((4*n*n - 1) ./ denominator);
        b(segment(usable)) = sqrt( ...
            ((2*n + 1).*((n - 1)^2 - mm.^2)) ./ ...
            ((2*n - 3).*denominator));
    end
    cursor = cursor + n + 1;
end
m = (0:N).'; diagonal = zeros(N + 1, 1);
diagonal(2:end) = sqrt((2*m(2:end) + 1) ./ (2*m(2:end)));
catalog = struct('maximum_N', N, 'recurrence_a', a, ...
    'recurrence_b', b, 'diagonal_factor', diagonal, ...
    'next_degree_factor', sqrt(2*m + 3));
end

function Q = dense_hansen(Q, N)
if isnumeric(Q)
    Q = complex(double(Q));
    if ndims(Q)>3 || ~isequal([size(Q,1) size(Q,2) size(Q,3)], [2, 2*N + 1, N])
        error('swe_prepared_cuda:DenseQ', 'Dense Hansen Q has invalid size.');
    end
    return;
end
validate_sparse(Q, N);
Q1 = complex(zeros(2*N + 1, N)); Q2 = Q1;
for index = 1:numel(Q.m)
    n = Q.start_degree(index):Q.end_degree(index);
    slots = Q.offsets(index) + (1:numel(n));
    alpha = 1 ./ sqrt(2*pi*n.*(n + 1));
    if Q.m(index) > 0, alpha = alpha .* (-1)^Q.m(index); end
    row = Q.m(index) + N + 1;
    Q1(row, n) = Q.q1_scaled(slots).' ./ alpha;
    Q2(row, n) = Q.q2_scaled(slots).' ./ alpha;
end
Q = complex(zeros(2, 2*N + 1, N));
Q(1, :, :) = reshape(Q1, 1, 2*N + 1, N);
Q(2, :, :) = reshape(Q2, 1, 2*N + 1, N);
end

function alpha = hansen_alpha(N)
m = (-N:N).'; n = 1:N;
alpha = ones(2*N + 1, 1)*(1 ./ sqrt(2*pi*n.*(n + 1)));
positive = m > 0;
alpha(positive, :) = bsxfun(@times, alpha(positive, :), ...
    (-1).^m(positive));
end

function validate_sparse(Q, N)
required = {'format', 'N', 'm', 'start_degree', 'end_degree', ...
    'offsets', 'q1_scaled', 'q2_scaled', 'recurrence_a', ...
    'recurrence_b', 'active_m_count', 'packed_degree_slots'};
if ~isstruct(Q) || ~all(isfield(Q, required)) || ...
        ~strcmp(Q.format, 'SWE_SPARSE_M_FP64') || double(Q.N) ~= N
    error('swe_prepared_cuda:SparseQ', ...
        'Invalid sparse Hansen coefficient storage.');
end
end

function result = is_sparse(Q)
result = isstruct(Q) && isfield(Q, 'format') && ...
    strcmp(Q.format, 'SWE_SPARSE_M_FP64');
end

function value = option(options, name, fallback)
value = fallback;
if isstruct(options) && isfield(options, name) && ~isempty(options.(name))
    value = options.(name);
end
end
