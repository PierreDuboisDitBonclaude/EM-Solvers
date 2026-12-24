function varargout = direct_precision_payload(action, varargin)
%DIRECT_PRECISION_PAYLOAD Validate the existing limb/exponent transport shape.
switch action
    case 'read'
        x = varargin{1};
        if isstruct(x) && isfield(x, 'payload_precision_components')
            x = x.payload_precision_components;
        elseif isstruct(x) && isfield(x, 'payload_mantissa_exponent')
            x = x.payload_mantissa_exponent;
        elseif isstruct(x) && isfield(x, 'payload')
            x = x.payload;
        end
        if isnumeric(x)
            assert(~isempty(x) && all(isfinite(x(:))), 'direct_precision:Input', 'Input must be finite and nonempty.');
            shape = size(x); c = 1;
            r = real(double(x(:))); i = imag(double(x(:)));
            re = zeros(size(r)); ie = re;
        elseif isstruct(x) && isfield(x, 'mantissa') && isfield(x, 'exponent2')
            shape = size(x.mantissa); c = 1;
            r = real(double(x.mantissa(:))); i = imag(double(x.mantissa(:)));
            re = expand_exponent(x.exponent2, numel(r), c); ie = re;
        elseif isstruct(x) && all(isfield(x, {'real_components','imag_components'}))
            inferred = 1;
            if isfield(x,'value_size')
                inferred = numel(x.real_components)/prod(x.value_size);
            elseif ndims(x.real_components)>2
                inferred = size(x.real_components,ndims(x.real_components));
            end
            c = option(x, 'component_count', inferred);
            assert(isscalar(c) && isfinite(c) && c >= 1 && c == fix(c), 'direct_precision:Components', 'Invalid component_count.');
            if isfield(x, 'value_size')
                shape = double(x.value_size(:).');
            elseif c == 1
                shape = size(x.real_components);
            else
                shape = size(x.real_components); shape(end) = [];
            end
            if numel(shape) < 2, shape = [shape, 1]; end
            assert(numel(x.real_components) == prod(shape)*c && isequal(size(x.real_components),size(x.imag_components)), ...
                'direct_precision:Shape', 'Component arrays have inconsistent dimensions.');
            r = reshape(double(x.real_components), [], c);
            i = reshape(double(x.imag_components), [], c);
            re = expand_exponent(option(x,'real_exponent2',0), size(r,1), c);
            ie = expand_exponent(option(x,'imag_exponent2',0), size(r,1), c);
        else
            error('direct_precision:Payload', 'Expected numeric data or a real_components/imag_components or mantissa/exponent2 payload.');
        end
        assert(isreal(r) && isreal(i) && all(isfinite([r(:);i(:)])), 'direct_precision:Components', 'Limbs must be finite real doubles.');
        assert(all(isfinite([re(:);ie(:)])) && all([re(:);ie(:)] == fix([re(:);ie(:)])) && all(abs([re(:);ie(:)]) <= 2^30), ...
            'direct_precision:Exponent', 'Exponents must be finite integers within +/-2^30.');
        p = struct('real_components',r,'imag_components',i, ...
            'real_exponent2',re,'imag_exponent2',ie,'component_count',c,'value_size',shape);
        varargout{1} = p;
    case 'quantity'
        s = varargin{1}; name = varargin{2}; aliases = varargin{3};
        names = [{name}, aliases];
        x = [];
        for k = 1:numel(names)
            for suffix = {'_precision_components','_mantissa_exponent'}
                key = [names{k}, suffix{1}];
                if isfield(s,key), x = s.(key); break; end
            end
            if ~isempty(x), break; end
        end
        if isempty(x) && isfield(s,name), x = s.(name); end
        if isempty(x) && numel(varargin) >= 4, x = varargin{4}; end
        varargout{1} = drd_farfield.core.direct_precision_payload('read', x);
    case 'pack'
        p = varargin{1}; shape = varargin{2};
        c = size(p.real_components,2);
        p.real_components = reshape(p.real_components,[shape,c]);
        p.imag_components = reshape(p.imag_components,[shape,c]);
        p.real_exponent2 = reshape(p.real_exponent2,[shape,c]);
        p.imag_exponent2 = reshape(p.imag_exponent2,[shape,c]);
        p.component_count = c; p.value_size = shape;
        varargout{1} = p;
    case 'double'
        p = varargin{1};
        v = complex(sum(pow2(p.real_components,p.real_exponent2),2), ...
            sum(pow2(p.imag_components,p.imag_exponent2),2));
        varargout{1} = reshape(v,p.value_size);
    case 'scaled'
        p = varargin{1};
        r=p.real_components(:,1); i=p.imag_components(:,1);
        [~,rs]=log2(abs(r)); [~,is]=log2(abs(i));
        er=p.real_exponent2(:,1)+rs; ei=p.imag_exponent2(:,1)+is;
        er(r==0)=-Inf; ei(i==0)=-Inf;
        e=max(er,ei); e(~isfinite(e))=0;
        m = complex(pow2(p.real_components(:,1),p.real_exponent2(:,1)-e), ...
            pow2(p.imag_components(:,1),p.imag_exponent2(:,1)-e));
        if any(pow2(real(m),e-p.real_exponent2(:,1))~=r) || ...
                any(pow2(imag(m),e-p.imag_exponent2(:,1))~=i)
            varargout{1}=[]; return;
        end
        varargout{1} = struct('mantissa',reshape(m,p.value_size),'exponent2',reshape(e,p.value_size));
    case 'reject'
        for k = 1:numel(varargin)
            x = varargin{k};
            if ~isstruct(x), continue; end
            names = fieldnames(x);
            for j = 1:numel(names)
                name = names{j};
                if strcmp(name,'real_components') || strcmp(name,'mantissa') || ...
                        ~isempty(regexp(name,'_(precision_components|mantissa_exponent)$','once'))
                    error('direct_precision:CompatibilityPayload', 'Select scaled, DD, QD or MPFR to consume precise inputs.');
                end
                if isstruct(x.(name)), drd_farfield.core.direct_precision_payload('reject',x.(name)); end
            end
        end
    otherwise
        error('direct_precision:Action','Unknown payload operation.');
end
end

function e = expand_exponent(e,n,c)
e = double(e);
if isscalar(e)
    e = repmat(e,n,c);
elseif numel(e) == n
    e = repmat(reshape(e,n,1),1,c);
elseif numel(e) == n*c
    e = reshape(e,n,c);
else
    error('direct_precision:ExponentShape','Exponent dimensions do not match the components.');
end
end

function v = option(s,n,fallback)
v = fallback; if isfield(s,n), v = s.(n); end
end
