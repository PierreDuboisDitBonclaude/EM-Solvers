function varargout = local_current_transport(action, varargin)
% Solver-local lossless transport. Double views are metadata, never kernel input.
switch action
    case 'prepare'
        [varargout{1:5}] = prepare(varargin{:});
    case 'reorder'
        w = varargin{1}; order = varargin{2}; ns = w(1);
        a = reshape(w(6:end), w(4), 4*w(3));
        rows = [order; ns+order; 2*ns+order];
        a(1:3*ns,:) = a(rows,:);
        a(3*ns+(1:3*ns),:) = a(3*ns+rows,:);
        a(6*ns+(1:ns),:) = a(6*ns+order,:);
        w(6:end) = a(:); varargout{1} = w;
    case {'read','real'}
        w = varargin{1}; slot = varargin{2}; limbs = varargin{3};
        a = reshape(w(6:end), w(4), 4*w(3));
        z = struct('m',zeros(1,limbs),'e',0); v = struct('r',z,'i',z);
        for c = 1:w(3)
            v.r = add(v.r, normalized(a(slot,c),a(slot,2*w(3)+c),limbs));
            v.i = add(v.i, normalized(a(slot,w(3)+c),a(slot,3*w(3)+c),limbs));
        end
        if strcmp(action,'real')
            if any(v.i.m), error('current_transport:Real','Physical input must be real.'); end
            out = pow2(v.r.m,v.r.e);
            if any(~isfinite(out)) || (any(v.r.m) && ~any(out))
                error('current_transport:PhysicalRange','Physical input exceeds unscaled arithmetic range.');
            end
            varargout{1} = out;
        else
            varargout{1} = v;
        end
    case {'geometry','geometry_scaled'}
        w=varargin{1}; target=varargin{2}; local=varargin{3};
        ns=w(1); nt=w(2); L=max(4,2*w(3));
        values=cell(ns+nt,3); largest=-Inf;
        a=reshape(w(6:end),w(4),4*w(3));
        rotations=cell(3,3);
        for c=1:3
            for j=1:3
                if local, rotations{j,c}=normalized(double(j==c),0,L);
                else
                    r=drd_local.core.local_current_transport('read',w,7*ns+3+j+3*(c-1),L);
                    rotations{j,c}=r.r;
                end
            end
        end
        for row=1:(ns+nt)
            count=ns; start=0; point=row;
            if row>ns, count=nt; start=7*ns+12; point=row-ns; end
            relative=cell(1,3);
            for j=1:3
                relative{j}=wire_difference(a,start+point+count*(j-1),7*ns+j,w(3),L);
            end
            for c=1:3
                value=struct('m',zeros(1,L),'e',0);
                for j=1:3
                    value=add(value,product(relative{j},rotations{j,c}));
                end
                values{row,c}=value;
                if any(value.m), largest=max(largest,value.e); end
            end
        end
        if strcmp(action,'geometry_scaled'), varargout{1}=values; return; end
        shift=0;
        if isfinite(largest) && abs(largest)>256, shift=largest; end
        rows=1:ns; if target, rows=ns+(1:nt); end
        out=zeros(numel(rows),3);
        for row=1:numel(rows)
            for c=1:3
                value=values{rows(row),c};
                out(row,c)=pow2(sum(value.m),value.e-shift);
            end
        end
        varargout{1}=out; varargout{2}=shift;
    case 'view'
        [p,unused]=payload(varargin{1}); L=p.component_count;
        value=struct('m',zeros(1,max(4,L)),'e',0);
        for c=1:L
            value=add(value,normalized(p.real_components(c),p.real_exponent2(c),numel(value.m)));
        end
        varargout{1}=pow2(sum(value.m),value.e-varargin{2});
    case 'field'
        p = varargin{1};
        p.real_components = p.real_limb; p.imag_components = p.imag_limb;
        p = rmfield(p,{'real_limb','imag_limb'});
        varargout{1} = p;
    otherwise
        error('current_transport:Action','Unknown transport operation.');
end
end

function [source,target,phys,expansion,options] = prepare(source,target,phys,expansion,options)
physical_names={'k','f','c','mu_0','eps_0','eta_0_imp','eta_0_admit','lambda'};
for j=1:numel(physical_names)
    n=physical_names{j}; v=select(phys,n,n);
    if ~isempty(v), phys.(n)=v; end
end
original_phys=phys;
validation_limbs=4;
if strcmp(options.precision,'mpfr')
    validation_limbs=max(4,ceil(option(options,'precision_bits',256)/53));
end
validate_physical_scalars(phys,validation_limbs);
[px,source.xyz_m] = payload(select(source,'xyz_m','xyz'));
ns = size(source.xyz_m,1);
[pj,source.J_Apm] = payload(select(source,'J_Apm','J'));
[pw,source.dS_m2] = payload(select(source,'dS_m2','dS'));
% Positive weights may underflow only in the non-computational double view.
positive_weight = any(reshape(pw.real_components,[],pw.component_count)>0,2);
source.dS_m2(source.dS_m2==0 & positive_weight) = realmin;
[pc,expansion.center_xyz_m] = payload(select(expansion,'center_xyz_m',{'center_xyz','center'}));
[pt,target.xyz_m] = payload(select(target,'xyz_m','xyz'));
nt = size(target.xyz_m,1);
rotation = select(source,'axis_rotation_local_to_global',{'rotation_local_to_global','rotation'},eye(3));
[pr,rotation] = payload(rotation);
source.axis_rotation_local_to_global = rotation;
[po,origin] = payload(select(source,'axis_origin_xyz_m',{'axis_origin_xyz','axis_origin','origin'},[0,0,0]));
source.axis_origin_xyz_m=origin;
[pk,phys.k] = payload(phys.k);
if phys.k==0 && any(pk.real_components(:)>0), phys.k=realmin; end
[pe,phys.eta_0_imp] = payload(phys.eta_0_imp);
if phys.eta_0_imp==0 && any(pe.real_components(:)>0), phys.eta_0_imp=realmin; end
[p1,options.q1_factor] = payload(select(options,'q1_factor','q1',1));
[p2,options.q2_factor] = payload(select(options,'q2_factor','q2',1));
names = physical_names;
for j = 1:numel(names)
    if isfield(phys,names{j}) && isstruct(phys.(names{j}))
        [pp,phys.(names{j})] = payload(phys.(names{j}));
        if isscalar(phys.(names{j})) && phys.(names{j})==0 && any(pp.real_components(:)>0)
            phys.(names{j})=realmin;
        end
    end
end
minimum_radius=select(expansion,'minimum_sphere_radius_m','minimum_sphere_radius');
if ~isempty(minimum_radius)
    [options.current_transport_minimum_sphere,expansion.minimum_sphere_radius_m] = payload(minimum_radius);
    if expansion.minimum_sphere_radius_m==0, expansion.minimum_sphere_radius_m=realmin; end
end
if size(source.xyz_m,2) ~= 3 || ~isequal(size(source.J_Apm),[ns,3]) || ...
        numel(source.dS_m2) ~= ns || numel(expansion.center_xyz_m) ~= 3 || ...
        size(target.xyz_m,2) ~= 3 || ~isequal(size(rotation),[3,3])
    error('current_transport:Shape','Current, coordinate, weight or frame shape is inconsistent.');
end
parts = {px,pj,pw,pc,pr,pt,pk,pe,p1,p2};
expected = [3*ns,3*ns,ns,3,9,3*nt,1,1,1,1];
K = max(cellfun(@(p)p.component_count,parts)); total = sum(expected);
a = zeros(total,4*K); cursor = 0;
for j = 1:numel(parts)
    p = parts{j}; count = expected(j); L = p.component_count;
    if ~any(j==[2,9,10]) && any(p.imag_components(:))
        error('current_transport:Real','Coordinates, weights, frames and physical scalars must be real.');
    end
    if numel(p.real_components) ~= count*L
        error('current_transport:Shape','Physical scalar or payload shape is inconsistent.');
    end
    rows = cursor+(1:count);
    a(rows,1:L) = reshape(p.real_components,count,L);
    a(rows,K+(1:L)) = reshape(p.imag_components,count,L);
    a(rows,2*K+(1:L)) = reshape(p.real_exponent2,count,L);
    a(rows,3*K+(1:L)) = reshape(p.imag_exponent2,count,L);
    cursor = cursor+count;
end
convention = option(options,'time_convention',option(source,'time_convention','exp(+iwt)'));
sign_value = -1;
if strcmp(convention,'exp(-iwt)'), sign_value = 1;
elseif ~any(strcmp(convention,{'exp(+iwt)','exp(+j*omega*t)'}))
    error('current_transport:Convention','Unsupported current time convention.');
end
options.current_transport = [ns;nt;K;total;sign_value;a(:)];
% Reuse the same lossless differences for range checks, radii and output scaling.
options.transport_geometry=[];
variant=option(options,'kernel_variant','auto');
assert(any(strcmp(variant,{'auto','reference','accelerated'})), 'Invalid kernel_variant.');
native=~strcmp(option(options,'backend','mcode_serial'),'mcode_serial') && ~strcmp(variant,'reference');
if native && K<=32 && total<=intmax('int32') && ~isempty(which('drd_local.core.local_geometry_mex'))
    wave=scalar_value(pk,max(4,2*K));
    [x,y,shift,code]=drd_local.core.local_geometry_mex(options.current_transport,wave.m,wave.e, ...
        double(~strcmp(options.precision,'mpfr')),drd_local.core.local_native_thread_options(options));
    if code~=0
        % Preserve the exact error identifier and message of the reference.
        validate_supported_range(options.current_transport,options.precision,true,pk);
        error('current_transport:InconsistentCheck','Native and reference geometry checks disagree.');
    end
    options.transport_geometry=struct('source',x,'target',y,'shift',shift);
else
    if native && strcmp(variant,'accelerated')
        error('current_transport:NativeUnavailable','Build local_geometry_mex or select the reference implementation.');
    end
    validate_supported_range(options.current_transport,options.precision,true,pk);
end
options.current_transport_metadata=struct('center_xyz_m',pc, ...
    'rotation_local_to_global',pr,'translation_xyz_m',po, ...
    'phys',original_phys,'target_xyz_m',pt);
options.return_scaled_output = true;
options.return_precision_components = true;
end

function value = select(s,field,prefix,fallback)
if nargin<4, fallback=[]; end
value=fallback;
if isfield(s,field) && (~isempty(s.(field)) || isempty(fallback)), value=s.(field); end
if ischar(prefix), prefix={prefix}; end
prefix=unique([prefix,{field}],'stable');
for suffix={'_precision_components','_mantissa_exponent'}
    for j=1:numel(prefix)
        name=[prefix{j},suffix{1}];
        if isfield(s,name) && ~isempty(s.(name)), value=s.(name); return; end
    end
end
end

function [p,visible] = payload(value)
if isnumeric(value)
    if ~isa(value,'double') || issparse(value) || any(~isfinite(value(:)))
        error('current_transport:Type','Inputs must be finite full double arrays or precision payloads.');
    end
    p = struct('component_count',1,'real_components',real(value), ...
        'imag_components',imag(value),'real_exponent2',zeros(size(value)), ...
        'imag_exponent2',zeros(size(value)));
    visible=value; return;
end
if ~isstruct(value) || ~isscalar(value)
    error('current_transport:Payload','Expected a scalar precision payload.');
end
p=value;
if isfield(p,'mantissa') && isfield(p,'exponent2')
    p.real_components=real(p.mantissa); p.imag_components=imag(p.mantissa);
    p.real_exponent2=p.exponent2; p.imag_exponent2=p.exponent2;
    p.component_count=1;
elseif isfield(p,'real_mantissa')
    p.real_components=p.real_mantissa; p.imag_components=p.imag_mantissa;
    if ~isfield(p,'component_count'), p.component_count=1; end
elseif isfield(p,'real_limb')
    p.real_components=p.real_limb; p.imag_components=p.imag_limb;
end
if ~all(isfield(p,{'real_components','imag_components','component_count'}))
    error('current_transport:Payload','Payload requires real/imag_components and component_count.');
end
L=double(p.component_count); sz=size(p.real_components);
if ~isscalar(L)||~isfinite(L)||L<1||L~=fix(L)||~isequal(sz,size(p.imag_components))
    error('current_transport:Payload','Invalid component count or component shapes.');
end
if L>1
    if numel(sz)<3 || sz(end)~=L
        error('current_transport:Payload','Components must use a trailing limb dimension.');
    end
    shape=sz(1:end-1);
else
    shape=sz;
end
for side={'real','imag'}
    n=[side{1},'_components']; e=[side{1},'_exponent2'];
    components=p.(n);
    if ~isa(components,'double')||~isreal(components)||issparse(components)||any(~isfinite(components(:)))
        error('current_transport:Payload','Components must be finite full real doubles.');
    end
    if ~isfield(p,e), p.(e)=zeros(sz);
    elseif isscalar(p.(e)), p.(e)=repmat(double(p.(e)),sz);
    elseif isequal(size(p.(e)),shape), p.(e)=repmat(double(p.(e)),[ones(1,numel(shape)),L]);
    elseif ~isequal(size(p.(e)),sz)
        error('current_transport:Payload','Exponent shape must match values or components.');
    end
    ex=double(p.(e));
    if any(~isfinite(ex(:)))||any(ex(:)~=fix(ex(:)))||any(abs(ex(:))>2^52)
        error('current_transport:Payload','Exponents must be exactly represented binary integers.');
    end
    p.(e)=ex;
end
visible=reshape(sum(pow2(reshape(p.real_components,[],L), ...
    reshape(p.real_exponent2,[],L)),2)+1i*sum(pow2( ...
    reshape(p.imag_components,[],L),reshape(p.imag_exponent2,[],L)),2),shape);
% Saturated views allow representable scaled answers from out-of-range J.
visible=complex(max(-realmax,min(realmax,real(visible))), ...
    max(-realmax,min(realmax,imag(visible))));
if ~any(imag(visible(:))), visible=real(visible); end
end

function s=normalized(v,e,L)
s=struct('m',zeros(1,L),'e',e);
if v==0, s.e=0; return; end
[m,q]=log2(abs(v)); s.m(1)=sign(v)*m; s.e=e+q;
end
function a=add(a,b)
if ~any(a.m), a=b; return; end
if ~any(b.m), return; end
if a.e<b.e, t=a; a=b; b=t; end
d=a.e-b.e;
if d>53*numel(a.m)+4, return; end
terms=[a.m,pow2(b.m,-d)]; a.m(:)=0;
for t=terms
    if t==0, continue; end
    for i=1:numel(a.m)
        s=a.m(i)+t; v=s-a.m(i);
        t=(a.m(i)-(s-v))+(t-v); a.m(i)=s;
        if t==0, break; end
    end
end
i=find(a.m~=0,1);
if isempty(i), a.e=0; else, [~,q]=log2(abs(a.m(i))); a.m=pow2(a.m,-q); a.e=a.e+q; end
end
function v=option(s,n,f)
v=f; if isfield(s,n)&&~isempty(s.(n)), v=s.(n); end
end
function result=product(a,b)
L=numel(a.m); result=struct('m',zeros(1,L),'e',0);
% Exact zero terms have zero product and residual; all nonzero terms retain
% their original order, including every low limb and its exponent.
for i=find(a.m~=0)
    for j=find(b.m~=0)
        v=a.m(i)*b.m(j); splitter=134217729;
        t=splitter*a.m(i); ah=t-(t-a.m(i)); al=a.m(i)-ah;
        t=splitter*b.m(j); bh=t-(t-b.m(j)); bl=b.m(j)-bh;
        residual=((ah*bh-v)+ah*bl+al*bh)+al*bl;
        result=add(result,normalized(v,a.e+b.e,L));
        result=add(result,normalized(residual,a.e+b.e,L));
    end
end
end
function validate_physical_scalars(phys,L)
names=fieldnames(phys);
for j=1:numel(names)
    if ~any(strcmp(names{j},{'f','k','mu_0','eps_0','eta_0_imp','eta_0_admit','lambda','c'})), continue; end
    v=scalar_value(phys.(names{j}),L);
    if ~any(v.m) || v.m(find(v.m~=0,1))<0
        error('current_transport:Physics','Physical scalars must be positive.');
    end
end
if all(isfield(phys,{'k','f','c'}))
    left=product(scalar_value(phys.k,L),scalar_value(phys.c,L));
    right=product(scalar_value(phys.f,L),normalized(2*pi,0,L));
    negative=right; negative.m=-negative.m; difference=add(left,negative);
    relative=pow2(abs(sum(difference.m))/abs(sum(right.m)),difference.e-right.e);
    if relative>1e-10
        error('current_transport:Physics','phys.k is inconsistent with phys.f and phys.c.');
    end
end
end
function value=scalar_value(input,limbs)
[p,unused]=payload(input); L=p.component_count;
if numel(p.real_components)~=L || any(p.imag_components(:))
    error('current_transport:Physics','Physical constants must be real scalar payloads.');
end
value=ordered_sum(p.real_components(:),p.real_exponent2(:),limbs);
end
function value=ordered_sum(components,exponents,L)
% Cancel large terms before aligning smaller terms to a common exponent.
terms=cell(numel(components),1); order=zeros(numel(components),1);
for j=1:numel(components)
    terms{j}=normalized(components(j),exponents(j),L);
    order(j)=terms{j}.e;
    if components(j)==0, order(j)=-Inf; end
end
[unused,indices]=sort(order,'descend'); value=normalized(0,0,L);
for j=1:numel(indices), value=add(value,terms{indices(j)}); end
end
function relative=wire_difference(a,p,c,K,L)
relative=ordered_sum([a(p,1:K),-a(c,1:K)], ...
    [a(p,2*K+(1:K)),a(c,2*K+(1:K))],L);
end
function validate_supported_range(w,precision,local,k)
% The fixed-precision radial/angle kernels require unscaled unit arguments.
v=drd_local.core.local_current_transport('geometry_scaled',w,false,local);
largest=-Inf;
for row=1:size(v,1)
    exponents=[];
    for c=1:3
        if any(v{row,c}.m), exponents(end+1)=v{row,c}.e; end
    end
    if isempty(exponents), continue; end
    largest=max(largest,max(exponents));
    if ~strcmp(precision,'mpfr')
        if max(exponents)-min(exponents)>398
            error('current_transport:DirectionRange', ...
                'Fixed-precision nonzero direction components must be within 398 binary exponents.');
        end
        square=normalized(0,0,numel(v{row,1}.m));
        for c=1:3, square=add(square,product(v{row,c},v{row,c})); end
        half=floor(square.e/2);
        radius=normalized(sqrt(pow2(sum(square.m),square.e-2*half)),half,numel(square.m));
        wave=scalar_value(k,numel(square.m)); argument=product(wave,radius);
        if argument.e < -399 || argument.e > 40
            error('current_transport:ArgumentRange', ...
                'Fixed-precision radial arguments require 2^-400 <= k*r < 2^40.');
        end
    end
end
for row=1:size(v,1)
    for c=1:3
        if any(v{row,c}.m) && largest-v{row,c}.e>450
            error('current_transport:GeometryRange', ...
                'Geometry validation requires nonzero relative coordinates within 450 binary exponents.');
        end
    end
end
end
