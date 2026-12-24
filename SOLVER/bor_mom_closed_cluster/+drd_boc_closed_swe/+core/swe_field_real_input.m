function output = swe_field_real_input(action, input, varargin)
%SWE_REAL_INPUT Real physical inputs with per-limb binary exponents.
switch action
    case 'select'
        output = select(input,varargin{1});
    case 'canonical'
        output = canonical(input);
    case 'preview'
        p = canonical(input);
        [m,e]=scaled_preview(p); output=pow2(m,e);
    case 'scaled_preview'
        [m,e]=scaled_preview(canonical(input)); output=struct('mantissa',m,'exponent2',e);
    case 'sign'
        [m,~]=scaled_preview(canonical(input)); output=sign(m);
    case 'has_payload'
        value = select(input,varargin{1}); output = isstruct(value);
    case 'normalize'
        output = input;
        for key = varargin{1}
            value = select(input,key{1});
            if isempty(value), continue; end
            p = canonical(value);
            output.(key{1}) = drd_boc_closed_swe.core.swe_field_real_input('preview',p);
            output.([key{1} '_precision_components']) = p;
        end
    case 'layout'
        switch input.precision
            case {'fp64_compat','fp64_scaled'}, output = 1;
            case 'double_double', output = 2;
            case 'quad_double', output = 4;
            case 'mpfr'
                bits = 256;
                if isfield(input,'precision_bits'), bits = input.precision_bits; end
                output = ceil(bits/53)+1;
            otherwise, error('swe_field:PhysicalInput','Unknown precision.');
        end
    otherwise, error('swe_field:PhysicalInput','Unknown real-input operation.');
end
end

function value = select(input,names)
value = [];
if ischar(names), names = {names}; end
if ~isstruct(input) || ~isscalar(input), return; end
precise = [];
for k = 1:numel(names)
    name = names{k};
    if isfield(input,name) && ~isempty(input.(name))
        candidate = input.(name);
        if isempty(value), value = candidate; end
        if isstruct(candidate), precise = agree(precise,candidate,name); end
    end
    for suffix = {'_precision_components','_mantissa_exponent'}
        key = [name suffix{1}];
        if isfield(input,key) && ~isempty(input.(key))
            precise = agree(precise,input.(key),name);
        end
    end
end
if ~isempty(precise), value = precise; end
end

function p = agree(p,value,name)
value = canonical(value);
if ~isempty(p) && ~isequal(p,value)
    error('swe_field:PhysicalInputConflict','Conflicting physical payloads for %s.',name);
end
p = value;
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
    error('swe_field:PhysicalInput','A physical input must be numeric or a scalar payload.');
end
if ~isfield(p,'real_components')
    error('swe_field:PhysicalInput','A real physical payload needs real_components.');
end
r = p.real_components;
if ~isnumeric(r) || ~isreal(r) || ndims(r)>3 || any(~isfinite(r(:)))
    error('swe_field:PhysicalInput','Physical components must be finite real numbers.');
end
for key = {'imag_components','imag_mantissa'}
    if isfield(p,key{1})
        imaginary = p.(key{1});
        if any(imaginary(:) ~= 0)
            error('swe_field:PhysicalInput','Real physical inputs cannot have imaginary components.');
        end
    end
end
L = size(r,3);
if isfield(p,'component_count') && (~isscalar(p.component_count) || p.component_count ~= L)
    error('swe_field:PhysicalInput','Physical component_count is inconsistent.');
end
shape = [size(r,1),size(r,2)];
e = zeros(size(r));
if isfield(p,'real_exponent2'), e = p.real_exponent2; end
if isscalar(e), e = repmat(e,size(r));
elseif isequal(size(e),shape), e = repmat(e,1,1,L); end
if ~isnumeric(e) || ~isreal(e) || ~isequal(size(e),size(r)) || ...
        any(~isfinite(double(e(:)))) || any(double(e(:)) ~= fix(double(e(:)))) || ...
        any(abs(double(e(:))) > 2^30)
    error('swe_field:PhysicalInput','Invalid physical binary exponents.');
end
p = struct('real_components',double(r),'real_exponent2',int64(e),'component_count',L);
end


function [mantissa,exponent]=scaled_preview(p)
shape=[size(p.real_components,1),size(p.real_components,2)];
m=reshape(p.real_components,[],p.component_count);
e=double(reshape(p.real_exponent2,[],p.component_count));
mantissa=zeros(size(m,1),1); exponent=mantissa;
for row=1:size(m,1)
    accum=[]; powers=[];
    for term=1:size(m,2)
        [x,xe]=binary_term(m(row,term),e(row,term)); next=[]; next_power=[];
        for slot=1:numel(accum)
            y=accum(slot); ye=powers(slot);
            if x==0, x=y; xe=ye; continue; end
            if xe<ye, t=x; x=y; y=t; t=xe; xe=ye; ye=t; end
            if xe-ye>54, hi=x; he=xe; lo=y; le=ye;
            else
                yy=pow2(y,ye-xe); hi=x+yy; virtual=hi-x;
                lo=(x-(hi-virtual))+(yy-virtual);
                [hi,he]=binary_term(hi,xe); [lo,le]=binary_term(lo,xe);
            end
            if lo~=0, next(end+1)=lo; next_power(end+1)=le; end
            x=hi; xe=he;
        end
        if x~=0, next(end+1)=x; next_power(end+1)=xe; end
        accum=next; powers=next_power;
    end
    if isempty(accum), continue; end
    exponent(row)=max(powers);
    mantissa(row)=sum(pow2(accum,powers-exponent(row)));
    [mantissa(row),exponent(row)]=binary_term(mantissa(row),exponent(row));
end
mantissa=reshape(mantissa,shape); exponent=reshape(exponent,shape);
end
function [m,e]=binary_term(m,e)
if m==0, e=0; else, [f,q]=log2(abs(m)); m=sign(m)*f; e=e+q; end
end
