function varargout = imported_swe_native_analyze(varargin)
%IMPORTED_SWE_NATIVE_ANALYZE Native field-to-Hansen-Q backend adapter.

root = fileparts(mfilename('fullpath'));
if nargin == 2 && ischar(varargin{1}) && strcmp(varargin{1}, 'available')
    varargout{1} = backend_available(root, varargin{2});
    return;
end
if nargin == 5 && ischar(varargin{1}) && strcmp(varargin{1}, 'radial')
    [varargout{1:nargout}] = radial_backend(root, varargin{2:end});
    return;
end
if nargin ~= 11
    error('imported_swe_native:Usage', ...
        'The native adapter is called internally by imported_swe.');
end

[C_r, C_theta, C_phi, grid, radial, radial_two, beta, radius_m, ...
    phys, backend, options] = deal(varargin{:}); %#ok<ASGLU>
activate_binary(root);
alpha = native_alpha(grid.N);
arguments = {C_r, C_theta, C_phi, grid.theta, alpha, radial, ...
    radial_two, beta, phys.k, phys.eta_0_admit, radius_m};
started = tic;
switch backend
    case 'native_cpu'
        if drd_import.native('exists', 'backends/native_cpu/fp64_compat/imported_swe_native/imported_swe_native_analyze.m', 'imported_swe_analyze_mex', 'file') ~= 3
            unavailable(backend);
        end
        Q = drd_import.native('call', 'backends/native_cpu/fp64_compat/imported_swe_native/imported_swe_native_analyze.m', 'imported_swe_analyze_mex', arguments{:});
        implementation = 'c++_openmp_high_order_projection';
    case 'cuda_fp64'
        if drd_import.native('exists', 'backends/native_cpu/fp64_compat/imported_swe_native/imported_swe_native_analyze.m', 'imported_swe_cuda_analyze_mex', 'file') ~= 3
            unavailable(backend);
        end
        library = drd_import.resource_path(root, 'bin', 'imported_swe_cuda_backend.dll');
        if drd_import.native('exists', 'backends/native_cpu/fp64_compat/imported_swe_native/imported_swe_native_analyze.m', library, 'file') ~= 2, unavailable(backend); end
        Q = drd_import.native('call', 'backends/native_cpu/fp64_compat/imported_swe_native/imported_swe_native_analyze.m', 'imported_swe_cuda_analyze_mex', library, arguments{:});
        implementation = 'native_cuda_fp64_high_order_projection';
    case {'matlab_parallel', 'octave_parallel'}
        Q = host_parallel_projection(C_r, C_theta, C_phi, grid, ...
            radial, radial_two, beta, radius_m, phys);
        implementation = [backend, '_high_order_projection'];
    otherwise
        error('imported_swe_native:Backend', ...
            'Unsupported packaged backend: %s.', backend);
end
if any(strcmp(backend, {'native_cpu', 'cuda_fp64'}))
    radial_source = [backend, '_scaled_high_order_radial'];
else
    radial_source = 'mandatory_high_order_mcode_radial';
end
detail = struct('backend', backend, 'implementation', implementation, ...
    'precision', 'fp64', 'elapsed_seconds', toc(started), ...
    'interpolation_used', false, ...
    'radial_source', radial_source);
varargout = {Q, detail};
end

function [radial, radial_two, detail] = radial_backend( ...
        root, backend, family, N, argument)
activate_binary(root);
started = tic;
switch backend
    case 'native_cpu'
        if drd_import.native('exists', 'backends/native_cpu/fp64_compat/imported_swe_native/imported_swe_native_analyze.m', 'imported_swe_radial_mex', 'file') ~= 3
            unavailable(backend);
        end
        [radial, radial_two, raw] = drd_import.native('call', 'backends/native_cpu/fp64_compat/imported_swe_native/imported_swe_native_analyze.m', 'imported_swe_radial_mex',  ...
            family, N, argument);
        implementation = 'c++_scaled_high_order_radial';
    case 'cuda_fp64'
        if drd_import.native('exists', 'backends/native_cpu/fp64_compat/imported_swe_native/imported_swe_native_analyze.m', 'imported_swe_cuda_analyze_mex', 'file') ~= 3
            unavailable(backend);
        end
        library = drd_import.resource_path(root, 'bin', 'imported_swe_cuda_backend.dll');
        if drd_import.native('exists', 'backends/native_cpu/fp64_compat/imported_swe_native/imported_swe_native_analyze.m', library, 'file') ~= 2, unavailable(backend); end
        [radial, radial_two, raw] = drd_import.native('call', 'backends/native_cpu/fp64_compat/imported_swe_native/imported_swe_native_analyze.m', 'imported_swe_cuda_analyze_mex',  ...
            'radial', library, family, N, argument);
        implementation = 'cuda_scaled_high_order_radial';
    otherwise
        error('imported_swe_native:RadialBackend', ...
            'Backend %s has no native radial implementation.', backend);
end
detail = struct('family', family, 'orders', 1:N, ...
    'arguments', argument, 'backend', backend, ...
    'implementation', implementation, 'precision', 'fp64', ...
    'maximum_j_recurrence_residual', raw(1), ...
    'maximum_y_recurrence_residual', raw(2), ...
    'minimum_exponent2', raw(3), 'maximum_exponent2', raw(4), ...
    'underflowed_values', raw(5), 'overflowed_values', raw(6), ...
    'miller_used', raw(7) == 2, 'elapsed_seconds', toc(started), ...
    'public_path', 'mandatory_high_order_native');
end

function available = backend_available(root, backend)
activate_binary(root);
switch backend
    case 'native_cpu'
        available = drd_import.native('exists', 'backends/native_cpu/fp64_compat/imported_swe_native/imported_swe_native_analyze.m', 'imported_swe_analyze_mex', 'file') == 3 && ...
            drd_import.native('exists', 'backends/native_cpu/fp64_compat/imported_swe_native/imported_swe_native_analyze.m', 'imported_swe_radial_mex', 'file') == 3;
    case 'cuda_fp64'
        available = drd_import.native('exists', 'backends/native_cpu/fp64_compat/imported_swe_native/imported_swe_native_analyze.m', 'imported_swe_cuda_analyze_mex', 'file') == 3 && ...
            drd_import.native('exists', 'backends/native_cpu/fp64_compat/imported_swe_native/imported_swe_native_analyze.m', drd_import.resource_path(root, 'bin', ...
                'imported_swe_cuda_backend.dll'), 'file') == 2;
    case 'matlab_parallel'
        available = exist('OCTAVE_VERSION', 'builtin') == 0 && ...
            license('test', 'Distrib_Computing_Toolbox');
    case 'octave_parallel'
        available = exist('OCTAVE_VERSION', 'builtin') ~= 0;
    otherwise
        available = false;
end
end

function Q = host_parallel_projection(C_r, C_theta, C_phi, grid, ...
        radial, radial_two, beta, radius_m, phys)
N = grid.N;
M = grid.M;
alpha = native_alpha(N);
q1_rows = cell(M, 1);
q2_rows = cell(M, 1);
parfor source_row = 1:M
    m = source_row - N - 1;
    [P, D, V] = native_legendre( ...
        m, 1:N, grid.theta);
    P = reshape(P, N, grid.ts);
    D = reshape(D, N, grid.ts);
    V = reshape(V, N, grid.ts);
    cr = C_r(source_row, :);
    ct = C_theta(source_row, :);
    cp = C_phi(source_row, :);
    radial_projection = sum(bsxfun(@times, P, cr), 2).';
    d_phi_projection = sum(bsxfun(@times, D, cp), 2).';
    m_theta_projection = sum(bsxfun(@times, V, ct), 2).';
    d_theta_projection = sum(bsxfun(@times, D, ct), 2).';
    m_phi_projection = sum(bsxfun(@times, V, cp), 2).';
    s1 = alpha(source_row, :).*radial.* ...
        (1i*m_theta_projection - d_phi_projection);
    s2 = alpha(source_row, :).*radial.*beta.*radial_projection + ...
        alpha(source_row, :).*radial_two.* ...
        (d_theta_projection + 1i*m_phi_projection);
    target_row = M + 1 - source_row;
    target_m = target_row - N - 1;
    factor = sqrt(phys.eta_0_admit)/phys.k*(-1)^target_m;
    denominator_1 = radial.^2;
    if isinf(radius_m)
        denominator_2 = radial_two.^2;
    else
        n = 1:N;
        denominator_2 = radial_two.^2 + ...
            n.*(n + 1).*radial.^2/(phys.k*radius_m)^2;
    end
    q1_rows{source_row} = factor*s1./denominator_1;
    q2_rows{source_row} = factor*s2./denominator_2;
end
Q = complex(zeros(2, M, N));
for source_row = 1:M
    target_row = M + 1 - source_row;
    Q(1, target_row, :) = reshape(q1_rows{source_row}, 1, 1, N);
    Q(2, target_row, :) = reshape(q2_rows{source_row}, 1, 1, N);
end
end

function alpha = native_alpha(N)
m = (-N:N).';
n = 1:N;
alpha = ones(2*N + 1, 1)*(1./sqrt(2*pi*n.*(n + 1)));
positive = m > 0;
alpha(positive, :) = bsxfun(@times, ...
    alpha(positive, :), (-1).^m(positive));
end

function [P, D, V] = native_legendre(m_value, n_values, theta)
absolute_m = abs(m_value);
n_values = n_values(:).';
theta = theta(:).';
maximum_n = max(n_values);
P = zeros(numel(n_values), numel(theta));
D = zeros(size(P));
V = zeros(size(P));
for point = 1:numel(theta)
    x = cos(theta(point));
    sine_value = sin(theta(point));
    at_pole = abs(sine_value) <= 32*eps;
    p = zeros(1, maximum_n + 1);
    d = zeros(1, maximum_n + 1);
    if absolute_m == 0
        p(1) = 1/sqrt(2);
    elseif at_pole
        diagonal = 1/sqrt(2);
        diagonal_derivative = 0;
        for order = 1:absolute_m
            factor = sqrt((2*order + 1)/(2*order));
            next_derivative = factor*(x*diagonal + ...
                sine_value*diagonal_derivative);
            diagonal = factor*sine_value*diagonal;
            diagonal_derivative = next_derivative;
        end
        p(absolute_m + 1) = diagonal;
        d(absolute_m + 1) = diagonal_derivative;
    else
        log2_diagonal = -0.5;
        for order = 1:absolute_m
            log2_diagonal = log2_diagonal + ...
                0.5*log2((2*order + 1)/(2*order));
        end
        log2_diagonal = log2_diagonal + absolute_m*log2(sine_value);
        exponent2 = floor(log2_diagonal);
        if exponent2 >= -1073
            p(absolute_m + 1) = pow2( ...
                2.^(log2_diagonal - exponent2), exponent2);
        end
        d(absolute_m + 1) = absolute_m*x/sine_value* ...
            p(absolute_m + 1);
    end
    if absolute_m < maximum_n
        factor = sqrt(2*absolute_m + 3);
        p(absolute_m + 2) = factor*x*p(absolute_m + 1);
        d(absolute_m + 2) = factor*(-sine_value*p(absolute_m + 1) + ...
            x*d(absolute_m + 1));
    end
    for n = absolute_m + 2:maximum_n
        a = sqrt((4*n^2 - 1)/(n^2 - absolute_m^2));
        b = sqrt(((2*n + 1)*((n - 1)^2 - absolute_m^2))/ ...
            ((2*n - 3)*(n^2 - absolute_m^2)));
        p(n + 1) = a*x*p(n) - b*p(n - 1);
        d(n + 1) = a*(-sine_value*p(n) + x*d(n)) - b*d(n - 1);
    end
    valid = n_values >= absolute_m;
    columns = n_values(valid) + 1;
    P(valid, point) = p(columns);
    D(valid, point) = d(columns);
    if at_pole
        V(valid, point) = m_value*x*d(columns);
    else
        V(valid, point) = m_value*p(columns)/sine_value;
    end
end
end

function activate_binary(root)
if exist('OCTAVE_VERSION', 'builtin') ~= 0
    directory = drd_import.resource_path(root, 'bin', 'octave');
else
    directory = drd_import.resource_path(root, 'bin', 'matlab');
end
if exist(directory, 'dir') == 7 && isempty(strfind(path, directory)) %#ok<STREMP>

end
end

function unavailable(backend)
error('imported_swe_native:Unavailable', ...
    ['Backend %s is not built for this environment. Run the build ', ...
     'function in backends/imported_swe_native.'], backend);
end
