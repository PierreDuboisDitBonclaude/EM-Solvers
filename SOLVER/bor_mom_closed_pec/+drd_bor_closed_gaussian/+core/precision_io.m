function varargout = precision_io(action,varargin)
%PRECISION_IO Solver-local input conversion; no GUI or other solver dependency.
% The identical implementation is owned by each independently movable solver.
switch action
    case 'inputs'
        mode=canonical_mode(varargin{1}); args=varargin{2}; options=varargin{3};
        report=struct('policy','convert_at_solver_entry','compute_precision',mode, ...
            'input_formats',{{}},'conversions',{{}},'underflow_count',0);
        for k=1:numel(args)
            [args{k},report]=walk(args{k},mode,options,sprintf('argument%d',k),report);
        end
        report.input_formats=unique(report.input_formats,'stable');
        report.changed=~isempty(report.conversions);
        varargout={args,report};
    case 'value'
        varargout{1}=convert_value(varargin{1},canonical_mode(varargin{2}),varargin{3});
    case 'scan'
        varargout{1}=scan(varargin{1});
    case 'mode'
        varargout{1}=canonical_mode(varargin{1});
    case 'stack'
        parts=varargin{1};
        if ~iscell(parts),varargout{1}=parts;return;end
        assert(~isempty(parts),'precision_io:Empty','No fields supplied.');
        ps=cellfun(@read_payload,parts,'UniformOutput',false);
        shape=ps{1}.value_size; n=max(cellfun(@(p)p.component_count,ps));
        out=ps{1};
        for key=limb_keys()
            values=cell(size(ps));
            for k=1:numel(ps)
                assert(isequal(ps{k}.value_size,shape),'precision_io:Shape','Field sample dimensions differ.');
                v=ps{k}.(key{1});v(:,end+1:n)=0;values{k}=reshape(v,[shape 1 n]);
            end
            out.(key{1})=cat(numel(shape)+1,values{:});
        end
        out.value_size=[shape numel(parts)];out.component_count=n;
        varargout{1}=out;
    otherwise,error('precision_io:Action','Unknown precision IO action.');
end
end

function [x,report]=walk(x,mode,o,path,report)
if isstruct(x)&&isscalar(x)&&isfield(x,'format_id')&&strcmp(x.format_id,'drd_hansen_q_binary_limb_v1')
    [x.Q1,report]=walk(x.Q1,mode,o,[path '.Q1'],report);
    [x.Q2,report]=walk(x.Q2,mode,o,[path '.Q2'],report);
    x.precision=mode;
    if isstruct(x.Q1),x.component_count=x.Q1.component_count;x.precision_bits=x.Q1.precision_bits;
    else,x.component_count=1;x.precision_bits=53;end
elseif is_payload(x)
    [x,event]=convert_value(x,mode,o);event.path=path;
    report.input_formats{end+1}=event.input_format;
    if event.changed,report.conversions{end+1}=event;end
    report.underflow_count=report.underflow_count+event.underflow_count;
elseif iscell(x)
    for k=1:numel(x),[x{k},report]=walk(x{k},mode,o,sprintf('%s{%d}',path,k),report);end
elseif isstruct(x)
    if numel(x)>1
        values=cell(size(x));for k=1:numel(x),[values{k},report]=walk(x(k),mode,o,sprintf('%s(%d)',path,k),report);end
        x=reshape([values{:}],size(x));return;
    end
    if isempty(x),return;end
    done={};explicit_frame={};
    for key={'center_xyz_m','translation_xyz_m','rotation_local_to_global'}
        if (isfield(x,key{1})&&is_payload(x.(key{1})))||isfield(x,[key{1} '_precision_components'])
            explicit_frame{end+1}=key{1};
        end
    end
    if isfield(x,'Q')&&is_payload(x.Q)&&~isfield(x,'Q_precision')
        [value,report]=walk(x.Q,mode,o,[path '.Q'],report);x.Q=preview(value);
        if isstruct(value),x.Q_precision=encode_q(value,mode,o);end
        done={'Q','Q_precision'};
    end
    if isfield(x,'Q_precision')&&isstruct(x.Q_precision)&&isfield(x.Q_precision,'format_id')
        [q,report]=walk(x.Q_precision,mode,o,[path '.Q_precision'],report);
        if strcmp(mode,'fp64_compat')
            N=q.order_N;dense=complex(zeros(2,2*N+1,N));rows=q.m_values+N+1;
            dense(1,rows,:)=reshape(q.Q1,[1 numel(rows) N]);dense(2,rows,:)=reshape(q.Q2,[1 numel(rows) N]);
            x.Q=dense;x=rmfield(x,'Q_precision');
        else,x.Q_precision=q;end
        done={'Q','Q_precision'};
    end
    names=fieldnames(x);
    % Retained siblings are authoritative; discard the stale preview together.
    for j=1:numel(names)
        key=names{j};base=regexprep(key,'_(precision_components|mantissa_exponent)$','');
        if strcmp(key,base)||any(strcmp(done,base)),continue;end
        precise=[base '_precision_components'];scaled=[base '_mantissa_exponent'];
        if isfield(x,precise)&&~isempty(x.(precise)),value=x.(precise);
        elseif isfield(x,scaled)&&~isempty(x.(scaled)),value=x.(scaled);
        else,continue;end
        if ~is_payload(value),continue;end
        [value,report]=walk(value,mode,o,[path '.' base],report);
        for alias={precise,scaled},if isfield(x,alias{1}),x=rmfield(x,alias{1});end,end
        x.(base)=preview(value);done{end+1}=base;
        if isstruct(value),x.(precise)=value;end
        % Field and current solvers historically use both short and unit names.
        unit=unit_alias(base,x);
        if ~strcmp(unit,base)
            x.(unit)=x.(base);done{end+1}=unit;
            for alias={[unit '_precision_components'],[unit '_mantissa_exponent']}
                if isfield(x,alias{1}),x=rmfield(x,alias{1});end
            end
            if isstruct(value),x.([unit '_precision_components'])=value;end
        end
    end
    names=fieldnames(x);
    for j=1:numel(names)
        key=names{j};
        if any(strcmp(done,key))||~isempty(regexp(key,'_(precision_components|mantissa_exponent)$','once')),continue;end
        [x.(key),report]=walk(x.(key),mode,o,[path '.' key],report);
    end
    if strcmp(mode,'fp64_compat')
        if isfield(x,'phys_precision')&&isfield(x,'phys')
            for key=fieldnames(x.phys_precision).'
                if isfield(x.phys,key{1}),x.phys.(key{1})=x.phys_precision.(key{1});end
            end
        end
        if isfield(x,'frame_precision')
            for key={'center_xyz_m','translation_xyz_m','rotation_local_to_global'}
                if isfield(x.frame_precision,key{1})&&~any(strcmp(explicit_frame,key{1}))
                    x.(key{1})=x.frame_precision.(key{1});
                end
            end
            if isfield(x,'plan')&&all(isfield(x,{'center_xyz_m','translation_xyz_m','rotation_local_to_global'}))
                x.plan.center_xyz_m=(x.center_xyz_m-x.translation_xyz_m)*x.rotation_local_to_global;
            end
        end
    end
elseif isnumeric(x)&&~isempty(x)
    report.input_formats{end+1}='fp64';
end
end

function name=unit_alias(name,s)
pairs={'E','E_Vpm';'E','E_radiation_V';'H','H_Apm';'H','H_radiation_A';'J','J_Apm';'xyz','xyz_m';'dS','dS_m2'; ...
    'direction','direction_xyz';'normal','normal_xyz'; ...
    'incident_E','incident_E_Vpm';'incident_H','incident_H_Apm'; ...
    'minimum_sphere_radius','minimum_valid_radius_m'};
for k=1:size(pairs,1)
    if strcmp(name,pairs{k,1})&&isfield(s,pairs{k,2}),name=pairs{k,2};return;end
end
end

function [out,event]=convert_value(x,mode,o)
p=read_payload(x);format=payload_format(p,x);
event=struct('input_format',format,'output_format',mode,'changed',false,'underflow_count',0);
if strcmp(mode,'fp64_compat')
    [r,~,ur]=round_parts(p.real_components,p.real_exponent2,false);
    [i,~,ui]=round_parts(p.imag_components,p.imag_exponent2,false);
    if any(~isfinite(r))||any(~isfinite(i)),error('precision_io:FP64Overflow','Input cannot be represented as finite FP64.');end
    if any(i),out=reshape(complex(r,i),p.value_size);else,out=reshape(r,p.value_size);end
    event.underflow_count=ur+ui;
    event.changed=isstruct(x);return;
end
n=1;bits=53;
switch mode
    case 'double_double',n=2;bits=106;
    case 'quad_double',n=4;bits=212;
    case 'mpfr',bits=option(o,'precision_bits',256);n=ceil(bits/53);
end
if isfield(x,'real_limb')&&strcmp(mode,'mpfr'),n=n+1;end
assert(isscalar(bits)&&isfinite(bits)&&bits>=53&&bits==fix(bits),'precision_io:Bits','Invalid precision_bits.');
out=p;
if p.component_count>n||strcmp(mode,'mpfr')
    for pair={{'real_components','real_exponent2'},{'imag_components','imag_exponent2'}}
        keys=pair{1};c=p.(keys{1});e=p.(keys{2});v=zeros(size(c,1),n);ex=v;
        % Round successive residuals, retaining wide exponent gaps of DD/QD.
        minimum=[];
        if strcmp(mode,'mpfr'),[~,~,~,top]=round_parts(c,e,true);minimum=top-bits+1;end
        for k=1:n
            [v(:,k),ex(:,k)]=round_parts(c,e,true,minimum);
            c=[c -v(:,k)];e=[e ex(:,k)];
        end
        out.(keys{1})=v;out.(keys{2})=ex;
    end
    out.component_count=n;
end
if isfield(x,'real_limb')
    for key=limb_keys(),out.(key{1})(:,end+1:n)=0;end
    out.component_count=n;out=pack_payload(out);padded=out;
    out=x;out.real_limb=padded.real_components;out.imag_limb=padded.imag_components;
    out.real_exponent2=padded.real_exponent2;out.imag_exponent2=padded.imag_exponent2;
    out.component_count=n;out.precision=mode;out.precision_bits=bits;
else
    out=pack_payload(out);out.precision=mode;out.precision_bits=bits;
end
event.changed=~strcmp(format,mode)||option(x,'precision_bits',bits)~=bits;
end

function q=encode_q(value,mode,o)
p=read_payload(value);shape=p.value_size;
assert(numel(shape)==3&&shape(1)==2&&shape(2)==2*shape(3)+1,'precision_io:Hansen','Invalid Hansen Q dimensions.');
N=shape(3);n=1;bits=53;
if strcmp(mode,'double_double'),n=2;bits=106;elseif strcmp(mode,'quad_double'),n=4;bits=212;
elseif strcmp(mode,'mpfr'),bits=option(o,'precision_bits',256);n=ceil(bits/53)+1;end
for key=limb_keys(),p.(key{1})(:,end+1:n)=0;p.(key{1})=reshape(p.(key{1}),[shape n]);end
q=struct('format_id','drd_hansen_q_binary_limb_v1','precision',mode,'precision_bits',bits, ...
    'component_count',n,'storage','active_m','order_N',N,'m_values',-N:N);
for family=1:2
    d=struct('format_id','drd_binary_limb_complex_v1','precision',mode,'precision_bits',bits,'component_count',n);
    d.real_limb=reshape(p.real_components(family,:,:,:),[shape(2) N n]);
    d.imag_limb=reshape(p.imag_components(family,:,:,:),[shape(2) N n]);
    d.real_exponent2=reshape(p.real_exponent2(family,:,:,:),[shape(2) N n]);
    d.imag_exponent2=reshape(p.imag_exponent2(family,:,:,:),[shape(2) N n]);q.(sprintf('Q%d',family))=d;
end
end

function value=preview(x)
if ~isstruct(x),value=x;return;end
p=read_payload(x);r=sum(pow2(p.real_components,p.real_exponent2),2);i=sum(pow2(p.imag_components,p.imag_exponent2),2);
if any(i),value=reshape(complex(r,i),p.value_size);else,value=reshape(r,p.value_size);end
end

function result=scan(x)
result=struct('components',1,'bits',53,'has_payload',false);
if is_payload(x)
    p=read_payload(x);result.components=p.component_count;result.bits=option(x,'precision_bits',53*p.component_count);result.has_payload=true;
    if isfield(x,'precision')
        mode=canonical_mode(x.precision);
        switch mode
            case {'fp64_compat','fp64_scaled'},result.bits=53;
            case 'double_double',result.bits=106;
            case 'quad_double',result.bits=212;
        end
        result.components=ceil(result.bits/53);
    end
elseif isstruct(x)
    for k=1:numel(x)
        names=fieldnames(x);for j=1:numel(names),result=merge_scan(result,scan(x(k).(names{j})));end
    end
elseif iscell(x)
    for k=1:numel(x),result=merge_scan(result,scan(x{k}));end
end
end
function a=merge_scan(a,b)
a.components=max(a.components,b.components);a.bits=max(a.bits,b.bits);a.has_payload=a.has_payload||b.has_payload;
end
function name=payload_format(p,x)
name='fp64_scaled';
if isfield(x,'precision'),name=canonical_mode(x.precision);return;end
if p.component_count>4,name='mpfr';
elseif p.component_count>2,name='quad_double';elseif p.component_count>1,name='double_double';end
end
function yes=is_payload(x)
yes=isstruct(x)&&isscalar(x)&&(isfield(x,'real_components')|| ...
    all(isfield(x,{'mantissa','exponent2'}))||isfield(x,'real_mantissa')||all(isfield(x,{'real_limb','imag_limb'})));
end
function p=read_payload(x)
if isnumeric(x)
    shape=size(x);r=real(double(x(:)));i=imag(double(x(:)));n=1;re=zeros(size(r));ie=re;
elseif all(isfield(x,{'mantissa','exponent2'}))
    shape=size(x.mantissa);r=real(double(x.mantissa(:)));i=imag(double(x.mantissa(:)));n=1;
    re=expand(x.exponent2,numel(r),1);ie=re;
else
    if isfield(x,'real_mantissa')
        x.real_components=x.real_mantissa;if isfield(x,'imag_mantissa'),x.imag_components=x.imag_mantissa;end
    end
    if isfield(x,'real_limb'),x.real_components=x.real_limb;x.imag_components=x.imag_limb;end
    if ~isfield(x,'imag_components'),x.imag_components=zeros(size(x.real_components));end
    shape=option(x,'value_size',[]);n=option(x,'component_count',[]);
    if isempty(n)
        if ~isempty(shape),n=numel(x.real_components)/prod(shape);else,n=size(x.real_components,3);end
    end
    if isempty(shape)
        shape=size(x.real_components);if n>1,shape(end)=[];end
    end
    if numel(shape)<2,shape=[shape 1];end
    assert(isscalar(n)&&isfinite(n)&&n>=1&&n==fix(n)&&n<2^20,'precision_io:Components','Invalid component count.');
    assert(prod(shape)*n==numel(x.real_components)&&isequal(size(x.real_components),size(x.imag_components)), ...
        'precision_io:Shape','Invalid payload dimensions.');
    r=reshape(double(x.real_components),[],n);i=reshape(double(x.imag_components),[],n);
    re=expand(option(x,'real_exponent2',0),size(r,1),n);ie=expand(option(x,'imag_exponent2',0),size(i,1),n);
end
assert(isreal(r)&&isreal(i)&&all(isfinite([r(:);i(:)])),'precision_io:Finite','Nonfinite precision components.');
assert(all(isfinite([re(:);ie(:)]))&&all([re(:);ie(:)]==fix([re(:);ie(:)]))&&all(abs([re(:);ie(:)])<=2^30), ...
    'precision_io:Exponent','Unsupported binary exponent.');
p=struct('real_components',r,'imag_components',i,'real_exponent2',re,'imag_exponent2',ie,'component_count',n,'value_size',shape);
end
function e=expand(e,rows,n)
e=double(e);if isscalar(e),e=repmat(e,rows,n);elseif numel(e)==rows,e=repmat(e(:),1,n); ...
elseif numel(e)==rows*n,e=reshape(e,rows,n);else,error('precision_io:Shape','Invalid exponent dimensions.');end
end
function p=pack_payload(p)
for key=limb_keys(),p.(key{1})=reshape(p.(key{1}),[p.value_size p.component_count]);end
end
function keys=limb_keys(),keys={'real_components','imag_components','real_exponent2','imag_exponent2'};end
function v=option(s,key,f),v=f;if isstruct(s)&&isfield(s,key)&&~isempty(s.(key)),v=s.(key);end,end
function mode=canonical_mode(mode)
mode=lower(strtrim(char(mode)));
switch mode
    case {'fp64','fp64_compact','compact','compat'},mode='fp64_compat';
    case 'scaled',mode='fp64_scaled';case 'dd',mode='double_double';case 'qd',mode='quad_double';
end
assert(any(strcmp(mode,{'fp64_compat','fp64_scaled','double_double','quad_double','mpfr'})), ...
    'precision_io:Precision','Unsupported precision.');
end

function [v,ex,lost,leading]=round_parts(c,e,scaled,minimum)
if nargin<4,minimum=[];end
v=zeros(size(c,1),1);ex=v;lost=0;leading=-Inf(size(v));
if size(c,2)==1&&isempty(minimum)
    [~,shift]=log2(abs(c));leading=e+shift-1;leading(c==0)=-Inf;
    if scaled,[v,shift]=log2(c);ex=e+shift;ex(c==0)=0;
    else
        v=c;use=c~=0&e~=0;[m,s]=log2(abs(c(use)));v(use)=sign(c(use)).*pow2(m,s+e(use));
        [actual,ae]=log2(abs(v(use)));lost=sum(abs(v(use))<realmin&(actual~=m|ae~=s+e(use)));
    end
    return;
end
for first=1:256:size(c,1)
    rows=first:min(first+255,size(c,1));bound=[];if ~isempty(minimum),bound=minimum(rows);end
    [v(rows),ex(rows),count,leading(rows)]=round_block(c(rows,:),e(rows,:),scaled,bound);lost=lost+count;
end
end

function [result,output_exponent,lost,top]=round_block(c,e,scaled,minimum)
% Exact signed base-2^26 bins preserve cancellation and distant sticky bits.
base=2^26;nr=size(c,1);result=zeros(nr,1);output_exponent=result;lost=0;top=-Inf(nr,1);
[row,~,term]=find(c);if isempty(term),return;end
row=row(:);term=term(:);selected=e(c~=0);[mantissa,exponent]=log2(abs(term));
integer=mantissa*2^53;low_bit=exponent+selected(:)-53;position=floor(low_bit/26);shift=low_bit-26*position;
a=pow2(mod(integer,base),shift);b=pow2(floor(integer/base),shift);
digits=[mod(a,base);floor(a/base)+mod(b,base);floor(b/base)];
[positions,~,column]=unique([position;position+1;position+2]);
bins=full(sparse(repmat(row,3,1),column,digits.*repmat(sign(term),3,1),nr,numel(positions)));
k=1;
while k<=numel(positions)
    carry=fix(bins(:,k)/base);bins(:,k)=bins(:,k)-carry*base;
    if any(carry)
        if k<numel(positions)&&positions(k+1)==positions(k)+1,bins(:,k+1)=bins(:,k+1)+carry;
        else,bins=[bins(:,1:k),carry,bins(:,k+1:end)];positions=[positions(1:k);positions(k)+1;positions(k+1:end)];end
    end
    k=k+1;
end
sgn=zeros(nr,1);
for k=numel(positions):-1:1,use=sgn==0&bins(:,k)~=0;sgn(use)=sign(bins(use,k));end
bins=bsxfun(@times,bins,sgn);carry=zeros(nr,1);gaps=false(size(bins));top=-Inf(nr,1);
for k=1:numel(positions)
    digit=bins(:,k)+carry;carry=floor(digit/base);bins(:,k)=digit-carry*base;
    use=bins(:,k)~=0;[~,p]=log2(bins(use,k));top(use)=26*positions(k)+p-1;
    if k<numel(positions)&&positions(k+1)>positions(k)+1,gaps(:,k)=carry<0;top(carry<0)=26*positions(k+1)-1;end
end
assert(~any(carry),'precision_io:Rounding','Unexpected final carry.');
valid=sgn~=0;unit=top-52;
if ~isempty(minimum),unit=max(unit,minimum);end
if ~scaled,valid=valid&top<=1023;unit=max(unit,-1074);end
whole=zeros(nr,1);guard=false(nr,1);sticky=guard;
for k=1:numel(positions)
    digit=bins(:,k);shift=26*positions(k)-unit;use=valid&digit~=0;
    whole(use)=whole(use)+floor(pow2(digit(use),shift(use)));
    middle=use&shift<0&shift>=-26;
    if any(middle)
        guard(middle)=guard(middle)|mod(floor(pow2(digit(middle),shift(middle)+1)),2)~=0;
        sticky(middle)=sticky(middle)|mod(digit(middle),pow2(ones(sum(middle),1),-shift(middle)-1))~=0;
    end
    sticky(use&shift < -26)=true;
    if k<numel(positions)&&any(gaps(:,k))
        use=valid&gaps(:,k);lo=26*(positions(k)+1);hi=26*positions(k+1)-1;start=max(unit,lo);take=use&start<=hi;
        if any(take)
            whole(take)=whole(take)+pow2(ones(sum(take),1),hi-unit(take)+1)-pow2(ones(sum(take),1),start(take)-unit(take));
        end
        guard(use)=guard(use)|(lo<=unit(use)-1&hi>=unit(use)-1);sticky(use)=sticky(use)|lo<unit(use)-1;
    end
end
whole=whole+double(guard&(sticky|mod(whole,2)~=0));
if scaled
    [result(valid),shift]=log2(sgn(valid).*whole(valid));output_exponent(valid)=unit(valid)+shift;
    output_exponent(result==0)=0;
else
    result(valid)=sgn(valid).*pow2(whole(valid),unit(valid));result(sgn~=0&top>1023)=sgn(sgn~=0&top>1023).*Inf;
    lost=sum(valid&top < -1022&(guard|sticky));
end
end
