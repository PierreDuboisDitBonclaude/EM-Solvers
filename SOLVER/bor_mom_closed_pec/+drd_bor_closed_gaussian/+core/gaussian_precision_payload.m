function varargout = gaussian_precision_payload(action, varargin)
%DIRECT_PRECISION_PAYLOAD Validate the existing limb/exponent transport shape.
switch action
    case 'sign'
        p=varargin{1};
        varargout{1}=reshape(real_sign(p.real_components,p.real_exponent2),p.value_size);
    case 'compare'
        varargout{1}=compare_real(varargin{:});
    case 'sum_sign'
        varargout{1}=real_sign(varargin{:});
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
        assert(~issparse(r) && ~issparse(i) && isreal(r) && isreal(i) && all(isfinite([r(:);i(:)])), 'direct_precision:Components', 'Limbs must be finite full real doubles.');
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
        varargout{1} = drd_bor_closed_gaussian.core.gaussian_precision_payload('read', x);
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
        v = sum(pow2(p.real_components,p.real_exponent2),2);
        if any(p.imag_components(:)~=0)
            v = complex(v,sum(pow2(p.imag_components,p.imag_exponent2),2));
        end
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
                if isstruct(x.(name)), drd_bor_closed_gaussian.core.gaussian_precision_payload('reject',x.(name)); end
            end
        end
    otherwise
        error('direct_precision:Action','Unknown payload operation.');
end
end

function e = expand_exponent(e,n,c)
assert(~issparse(e) && isreal(e),'direct_precision:Exponent','Exponents must be full real arrays.');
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

function result=compare_real(p,pi,q,qi)
a=p.real_components(pi,:); ae=p.real_exponent2(pi,:);
b=q.real_components(qi,:); be=q.real_exponent2(qi,:);
if size(a,1)==1 && size(b,1)>1, a=repmat(a,size(b,1),1); ae=repmat(ae,size(b,1),1); end
if size(b,1)==1 && size(a,1)>1, b=repmat(b,size(a,1),1); be=repmat(be,size(a,1),1); end
result=real_sign([a,-b],[ae,be]);
end

function result=real_sign(parts,exponents)
% Exact sparse radix-2^26 predicates, including cancellation and widely separated limbs.
result=zeros(size(parts,1),1);
positive=all(parts>=0,2); negative=all(parts<=0,2);
nonzero=any(parts~=0,2);
result(positive & nonzero)=1; result(negative & nonzero)=-1;
mixed=find(~positive & ~negative);
if size(parts,2)==2
    [m,e]=log2(abs(parts(mixed,:))); e=e+exponents(mixed,:);
    order=sign(e(:,1)-e(:,2)); same=order==0;
    order(same)=sign(m(same,1)-m(same,2));
    result(mixed)=sign(parts(mixed,1)).*order;
    return;
end
for row=mixed.'
    keep=parts(row,:)~=0; c=parts(row,keep); e=exponents(row,keep);
    if isempty(c), continue; end
    if all(c>0), result(row)=1; continue; end
    if all(c<0), result(row)=-1; continue; end
    [m,s]=log2(abs(c)); integers=m*2^53; bit=e+s-53;
    bin=floor(bit/26); remainder=bit-26*bin; radix=2^26;
    positions=[]; digits=[];
    for limb=1:numel(c)
        integer=integers(limb); position=bin(limb);
        while integer~=0
            digit=mod(integer,radix)*2^remainder(limb);
            positions=[positions,position,position+1]; %#ok<AGROW>
            digits=[digits,sign(c(limb))*mod(digit,radix),sign(c(limb))*floor(digit/radix)]; %#ok<AGROW>
            integer=floor(integer/radix); position=position+1;
        end
    end
    [positions,~,groups]=unique(positions);
    values=accumarray(groups(:),digits(:)).';
    index=1;
    while index<=numel(values)
        carry=fix(values(index)/radix);
        values(index)=values(index)-carry*radix;
        if carry~=0
            if index<numel(values) && positions(index+1)==positions(index)+1
                values(index+1)=values(index+1)+carry;
            else
                positions=[positions(1:index),positions(index)+1,positions(index+1:end)];
                values=[values(1:index),carry,values(index+1:end)];
            end
        end
        index=index+1;
    end
    top=find(values~=0,1,'last');
    if ~isempty(top), result(row)=sign(values(top)); end
end
end
