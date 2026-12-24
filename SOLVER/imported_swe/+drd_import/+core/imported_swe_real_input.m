function output = imported_swe_real_input(action, input, varargin)
%IMPORTED_SWE_REAL_INPUT Solver-local real payload selection and transport.
switch action
    case 'get'
        [value,~] = select(input,varargin{1});
        if isempty(value) && numel(varargin)>1, value = varargin{2}; end
        if isempty(value), output = []; else, output = canonical(value); end
    case 'canonical'
        output = canonical(input);
    case 'visible'
        output = real(drd_import.core.imported_swe_field_payload('visible',canonical(input)));
    case 'pack'
        p = canonical(input); L = varargin{1};
        if p.component_count > L
            error('imported_swe:PhysicalPrecisionLoss','Input needs %d components; selected precision accepts %d.',p.component_count,L);
        end
        output = zeros(numel(p.real_components)/p.component_count,2*L);
        output(:,1:p.component_count) = reshape(p.real_components,[],p.component_count);
        output(:,L+(1:p.component_count)) = double(reshape(p.real_exponent2,[],p.component_count));
    case 'normalize'
        output = input;
        if ~isstruct(input) || ~isscalar(input), return; end
        names = varargin{1}; limbs = varargin{2};
        for k = 1:numel(names)
            name = names{k};
            [value, precise] = select(input,name);
            if isempty(value), continue; end
            payload = canonical(value);
            if payload.component_count > limbs
                error('imported_swe:PhysicalPrecisionLoss','Selected precision has too few components for %s.',name);
            end
            output.(name) = real(drd_import.core.imported_swe_field_payload('visible',payload));
            if precise, output.([name '_precision_components']) = payload; end
            alias = [name '_mantissa_exponent'];
            if isfield(output,alias), output = rmfield(output,alias); end
        end
    case 'components'
        name = varargin{1}; limbs = varargin{2};
        [value,~] = select(input,name);
        if isempty(value), error('swe:PhysicalInput','Missing physical input %s.',name); end
        output = absolute_components(canonical(value),limbs);
    case 'cells'
        name = varargin{1}; limbs = varargin{2};
        [value,~] = select(input,name);
        if isempty(value), error('swe:PhysicalInput','Missing physical input %s.',name); end
        payload = canonical(value);
        components = absolute_components(payload,limbs);
        output = reshape(mat2cell(components,ones(size(components,1),1),limbs), ...
            [size(payload.real_components,1),size(payload.real_components,2)]);
    case 'has_payload'
        [~,output] = select(input,varargin{1});
    case 'layout'
        switch input.precision
            case {'fp64_compat','fp64_scaled'}, output = 1;
            case 'double_double', output = 2;
            case 'quad_double', output = 4;
            case 'mpfr'
                bits = 256;
                if isfield(input,'precision_bits'), bits = input.precision_bits; end
                output = ceil(bits/53)+1;
            otherwise, error('swe:PhysicalInput','Unknown precision.');
        end
    otherwise, error('swe:PhysicalInput','Unknown real-input operation.');
end
end

function [value,precise] = select(input,name)
value = []; precise = false;
if ~isstruct(input) || ~isscalar(input), return; end
if isfield(input,name)
    value = input.(name);
    precise = isstruct(value);
end
for suffix = {'_precision_components','_mantissa_exponent'}
    key = [name suffix{1}];
    if ~isfield(input,key) || isempty(input.(key)), continue; end
    candidate = input.(key);
    if precise && ~isequal(canonical(value),canonical(candidate))
        error('swe:PhysicalInputConflict','Conflicting physical payloads for %s.',name);
    end
    value = candidate; precise = true;
end
end

function p = canonical(value)
if isnumeric(value)
    p = struct('real_components',value);
elseif isstruct(value) && isscalar(value)
    p = value;
    if isfield(p,'mantissa') && isfield(p,'exponent2')
        p.real_components = p.mantissa; p.real_exponent2 = p.exponent2;
    elseif isfield(p,'real_mantissa')
        p.real_components = p.real_mantissa;
    end
else
    error('swe:PhysicalInput','A physical input must be numeric or a scalar payload.');
end
if ~isfield(p,'real_components')
    error('swe:PhysicalInput','A real physical payload needs real_components.');
end
r = p.real_components;
if ~isnumeric(r) || ~isreal(r) || ndims(r)>3 || any(~isfinite(r(:)))
    error('swe:PhysicalInput','Physical components must be finite real numbers.');
end
for key = {'imag_components','imag_mantissa'}
    if isfield(p,key{1}) && any(p.(key{1})(:) ~= 0)
        error('swe:PhysicalInput','Real physical inputs cannot have imaginary components.');
    end
end
L = size(r,3);
if isfield(p,'component_count') && (~isscalar(p.component_count) || p.component_count ~= L)
    error('swe:PhysicalInput','Physical component_count is inconsistent.');
end
shape = [size(r,1),size(r,2)];
e = zeros(shape);
if isfield(p,'real_exponent2'), e = p.real_exponent2; end
if ~isnumeric(e) || ~isreal(e) || ...
        (~isequal(size(e),shape) && ~isequal(size(e),size(r))) || ...
        any(~isfinite(double(e(:)))) || any(double(e(:)) ~= fix(double(e(:)))) || ...
        any(abs(double(e(:))) > flintmax)
    error('swe:PhysicalInput','Invalid physical binary exponents.');
end
if isequal(size(e),shape), e = repmat(e,1,1,L); end
p = struct('real_components',double(r),'imag_components',zeros(size(r)), ...
    'real_exponent2',int64(e),'imag_exponent2',zeros(size(r),'int64'),'component_count',L);
end

function values = absolute_components(p,limbs)
if p.component_count > limbs
    error('swe:PhysicalPrecisionLoss', ...
        'Physical input has %d components; selected arithmetic accepts %d.',p.component_count,limbs);
end
raw = reshape(p.real_components,[],p.component_count);
exponents = double(reshape(p.real_exponent2,[],p.component_count));
values = pow2(raw,exponents);
restored = pow2(values,-exponents);
if any(~isfinite(values(:))) || any(restored(:) ~= raw(:))
    error('swe:PhysicalInputRange', ...
        'Physical input components cannot be represented losslessly in the real-coordinate arithmetic.');
end
values(:,end+1:limbs) = 0;
end
