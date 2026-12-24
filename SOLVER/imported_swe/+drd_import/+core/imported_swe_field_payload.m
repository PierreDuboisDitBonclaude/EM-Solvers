function output = imported_swe_field_payload(action, input, varargin)
%IMPORTED_SWE_FIELD_PAYLOAD Validate and transport spherical field samples.
% The packed backend buffer contains L complex mantissa planes followed by
% L complex planes holding the separate per-limb binary exponents,
% one plane holding physical and sampling/reconstruction metadata, and one
% plane holding the signed CUT basis code and source azimuth in degrees.
switch action
    case 'normalize'
        output = input;
        names = {'E_r','E_theta','E_phi','H_r','H_theta','H_phi'};
        for k = 1:numel(names)
            name = names{k};
            candidates = {[name '_precision_components'], [name '_mantissa_exponent']};
            payload = [];
            if isfield(input, name) && isstruct(input.(name)), payload = input.(name); end
            for j = 1:numel(candidates)
                if isfield(input, candidates{j}) && ~isempty(input.(candidates{j}))
                    if ~isempty(payload) && ~isequal(payload, input.(candidates{j}))
                        error('imported_swe:FieldPayload', 'Conflicting payloads for %s.', name);
                    end
                    payload = input.(candidates{j});
                end
            end
            if isempty(payload), continue; end
            payload = canonical(payload);
            output.([name '_precision_components']) = payload;
            output.(name) = visible(payload);
            alias = [name '_mantissa_exponent'];
            if isfield(output,alias), output = rmfield(output,alias); end
        end
    case 'canonical'
        output = canonical(input);
    case 'visible'
        output = visible(canonical(input));
    case 'reorder'
        output = canonical(input);
        rows = varargin{1}; columns = varargin{2};
        output.real_components = output.real_components(rows, columns, :);
        output.imag_components = output.imag_components(rows, columns, :);
        output.real_exponent2 = output.real_exponent2(rows, columns, :);
        output.imag_exponent2 = output.imag_exponent2(rows, columns, :);
    case 'conjugate'
        output = canonical(input);
        output.imag_components = -output.imag_components;
    case 'pack'
        name = varargin{1}; options = varargin{2};
        L = layout(options);
        key = [name '_precision_components'];
        if isfield(input, key)
            p = canonical(input.(key));
        else
            p = canonical(input.(name));
        end
        if p.component_count > L
            error('imported_swe:FieldPrecisionLoss', ...
                '%s has %d components; selected precision accepts %d. Select a higher precision.', name, p.component_count, L);
        end
        shape = [size(p.real_components,1),size(p.real_components,2)];
        output = complex(zeros([shape, 2*L + 2]));
        output(:,:,1:p.component_count) = complex(p.real_components, p.imag_components);
        output(:,:,L+(1:p.component_count)) = complex(double(p.real_exponent2), double(p.imag_exponent2));
        metadata = zeros(shape);
        if isfield(input,'precision_magnetic'), metadata(1) = double(input.precision_magnetic); end
        if isfield(input,'precision_radius_normalization'), metadata(2) = 1; end
        sampling = zeros(shape);
        if isfield(input,'precision_sampling'), sampling(1:6) = input.precision_sampling; end
        if isfield(input,'precision_theta_ramp')
            if numel(metadata) >= 8, metadata(7:8) = input.precision_theta_ramp; end
        end
        if isfield(input,'precision_cut_basis')
            basis = input.precision_cut_basis;
            output(:,:,2*L+2) = repmat(complex(basis(:,1),basis(:,2)),1,shape(2));
            sampling(6) = 1;
        end
        output(:,:,2*L+1) = complex(metadata,sampling);
    case 'layout'
        output = layout(input);
    otherwise
        error('imported_swe:FieldPayload', 'Unknown payload operation.');
end
end

function L = layout(options)
switch options.precision
    case {'fp64_compat','fp64_scaled'}, L = 1;
    case 'double_double', L = 2;
    case 'quad_double', L = 4;
    case 'mpfr'
        bits = 256;
        if isfield(options, 'precision_bits'), bits = options.precision_bits; end
        L = ceil(bits/53) + 1;
    otherwise, error('imported_swe:FieldPayload', 'Unknown precision.');
end
end

function p = canonical(p)
if isnumeric(p)
    p = struct('real_components', real(double(p)), 'imag_components', imag(double(p)), 'component_count', 1);
elseif isstruct(p) && isscalar(p) && all(isfield(p,{'mantissa','exponent2'}))
    p = struct('real_components',real(p.mantissa),'imag_components',imag(p.mantissa), ...
        'real_exponent2',p.exponent2,'imag_exponent2',p.exponent2,'component_count',1);
elseif isstruct(p) && isscalar(p) && isfield(p, 'real_mantissa') && isfield(p, 'imag_mantissa')
    p.real_components = p.real_mantissa;
    p.imag_components = p.imag_mantissa;
    p.component_count = 1;
end
if ~isstruct(p) || ~isscalar(p) || ~all(isfield(p, {'real_components','imag_components'}))
    error('imported_swe:FieldPayload', 'Incomplete complex field payload.');
end
if ~isfield(p, 'component_count'), p.component_count = size(p.real_components, 3); end
L = double(p.component_count);
shape = [size(p.real_components,1), size(p.real_components,2)];
if ~isscalar(L) || ~isfinite(L) || L < 1 || L ~= fix(L) || ...
        size(p.real_components,3) ~= L || ndims(p.real_components) > 3 || ...
        ~isequal(size(p.real_components),size(p.imag_components))
    error('imported_swe:FieldPayload', 'Invalid field component dimensions.');
end
for key = {'real_components','imag_components'}
    v = p.(key{1});
    if ~isnumeric(v) || ~isreal(v) || any(~isfinite(v(:)))
        error('imported_swe:FieldPayload', 'Field limbs must be finite real numbers.');
    end
    p.(key{1}) = double(v);
end
for key = {'real_exponent2','imag_exponent2'}
    name = key{1};
    if ~isfield(p,name), p.(name) = zeros(shape,'int64'); end
    v = p.(name);
    if ~isnumeric(v) || ~isreal(v) || ...
            (~isequal(size(v),shape) && ~isequal(size(v),size(p.real_components))) || ...
            any(~isfinite(double(v(:)))) || any(double(v(:)) ~= fix(double(v(:)))) || ...
            any(abs(double(v(:))) > flintmax)
        error('imported_swe:FieldPayload', 'Invalid binary exponent array.');
    end
    if isequal(size(v),shape), v = repmat(v,1,1,L); end
    p.(name) = int64(v);
end
end

function v = visible(p)
v = complex(sum(pow2(p.real_components,double(p.real_exponent2)),3), ...
    sum(pow2(p.imag_components,double(p.imag_exponent2)),3));
end
