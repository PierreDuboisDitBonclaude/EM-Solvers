classdef PanelNumber
% Array of complex numbers with independent binary exponents per 53-bit limb.
properties
    wire
    shape
    bits
end
methods
    function a=PanelNumber(v,b)
        if nargin==0,return;end
        if isa(v,'PanelNumber'),assert(v.bits==b);a=v;return;end
        a.bits=b;l=ceil(b/53);
        if isstruct(v)
            p=drd_combine.core.direct_precision_payload('read',v);assert(p.component_count<=l,'Cannot discard source limbs.');
            a.shape=p.value_size;a.wire=zeros(prod(a.shape),4*l);jj=1:p.component_count;
            a.wire(:,[jj jj+l jj+2*l jj+3*l])=[p.real_components p.imag_components p.real_exponent2 p.imag_exponent2];
        else
            a.shape=size(v);a.wire=zeros(numel(v),4*l);a.wire(:,1)=real(v(:));a.wire(:,l+1)=imag(v(:));
        end
    end
    function p=payload(a)
        L=ceil(a.bits/53);j=1:L;p=struct('component_count',L,'value_size',a.shape,'precision_bits',a.bits, ...
            'real_components',a.wire(:,j),'imag_components',a.wire(:,L+j),'real_exponent2',a.wire(:,2*L+j),'imag_exponent2',a.wire(:,3*L+j));
        p=drd_combine.core.direct_precision_payload('pack',p,a.shape);
    end
    function v=double(a)
        l=ceil(a.bits/53);j=1:l;
        v=reshape(complex(sum(pow2(a.wire(:,j),a.wire(:,2*l+j)),2),sum(pow2(a.wire(:,l+j),a.wire(:,3*l+j)),2)),a.shape);
    end
    function v=size(a,varargin)
        if isempty(varargin),v=a.shape;else,i=varargin{1};if i>numel(a.shape),v=1;else,v=a.shape(i);end,end
    end
    function n=end(a,k,m),if m==1,n=prod(a.shape);else,n=a.shape(k);end,end
    function a=subsref(a,s)
        if strcmp(s(1).type,'()')
            ix=reshape(1:prod(a.shape),a.shape);ii=ix(s(1).subs{:});a.shape=size(ii);a.wire=a.wire(ii(:),:);
            if numel(s)>1,a=subsref(a,s(2:end));end
        else,a=builtin('subsref',a,s);end
    end
    function a=subsasgn(a,s,b)
        if strcmp(s(1).type,'()')
            assert(numel(s)==1);ix=reshape(1:prod(a.shape),a.shape);ii=ix(s.subs{:});b=PanelNumber(b,a.bits);
            a.wire(ii(:),:)=b.wire;
        else,a=builtin('subsasgn',a,s,b);end
    end
    function a=reshape(a,varargin)
        j=reshape(zeros(a.shape),varargin{:});a.shape=size(j);
    end
    function a=transpose(a),i=reshape(1:prod(a.shape),a.shape).';a.shape=size(i);a.wire=a.wire(i(:),:);end
    function a=uminus(a),l=ceil(a.bits/53);a.wire(:,1:2*l)=-a.wire(:,1:2*l);end
    function a=plus(a,b),a=PanelNumber.op('add',a,b);end
    function a=minus(a,b),a=PanelNumber.op('sub',a,b);end
    function a=times(a,b),a=PanelNumber.op('mul',a,b);end
    function a=rdivide(a,b),a=PanelNumber.op('div',a,b);end
    function a=mrdivide(a,b),a=rdivide(a,b);end
    function a=power(a,n)
        assert(isnumeric(n)&&isscalar(n)&&n>=0&&n==fix(n));v=PanelNumber(ones(a.shape),a.bits);
        while n~=0,if mod(n,2),v=v.*a;end;n=floor(n/2);if n,a=a.*a;end,end;a=v;
    end
    function a=mtimes(a,b)
        if prod(size(a))==1||prod(size(b))==1,a=a.*b;return;end
        assert(size(a,2)==size(b,1));v=PanelNumber.part(a,':',1).*PanelNumber.part(b,1,':');
        for j=2:size(a,2),v=v+PanelNumber.part(a,':',j).*PanelNumber.part(b,j,':');end;a=v;
    end
    function a=sum(a,dim)
        if dim==2,v=PanelNumber.part(a,':',1);for j=2:size(a,2),v=v+PanelNumber.part(a,':',j);end
        else,v=PanelNumber.part(a,1,':');for j=2:size(a,1),v=v+PanelNumber.part(a,j,':');end,end;a=v;
    end
    function a=cross(a,b,dim)
        assert(dim==2);u=cell(1,3);v=u;
        for j=1:3,u{j}=PanelNumber.part(a,':',j);v{j}=PanelNumber.part(b,':',j);end
        a=[u{2}.*v{3}-u{3}.*v{2},u{3}.*v{1}-u{1}.*v{3},u{1}.*v{2}-u{2}.*v{1}];
    end
    function a=repmat(a,varargin),i=repmat(reshape(1:prod(a.shape),a.shape),varargin{:});a.shape=size(i);a.wire=a.wire(i(:),:);end
    function a=horzcat(varargin),a=PanelNumber.catdim(2,varargin{:});end
    function a=vertcat(varargin),a=PanelNumber.catdim(1,varargin{:});end
    function a=sqrt(a),a=un(a,'sqrt');end
    function a=exp(a),a=un(a,'exp');end
    function a=log(a),a=un(a,'log');end
    function a=abs(a),a=un(a,'abs');end
    function a=cos(a),a=un(a,'cos');end
    function a=sin(a),a=un(a,'sin');end
    function a=atan2(a,b),a=PanelNumber.op('atan2',a,b);end
    function a=hypot(a,b),a=sqrt(a.*a+b.*b);end
    function v=sign(a),v=sign(a.wire(:,1));v=reshape(v,a.shape);end
    function v=isfinite(a),v=reshape(all(isfinite(a.wire),2),a.shape);end
    function v=lt(a,b),v=sign(minus(a,b))<0;end
    function v=gt(a,b),v=sign(minus(a,b))>0;end
    function v=ge(a,b),v=sign(minus(a,b))>=0;end
    function v=le(a,b),v=sign(minus(a,b))<=0;end
    function a=max(a,b)
        if ~isa(a,'PanelNumber'),a=PanelNumber(a,b.bits);end
        b=PanelNumber(b,a.bits);assert(isequal(a.shape,b.shape));sel=a<b;a.wire(sel(:),:)=b.wire(sel(:),:);
    end
    function a=un(a,key),a.wire=panel_arithmetic(key,a.bits,a.wire,zeros(1,size(a.wire,2)));end
end
methods(Static)
    function v=part(a,varargin)
        if isnumeric(a),v=a(varargin{:});else,v=subsref(a,struct('type','()','subs',{varargin}));end
    end
    function a=op(key,a,b)
        if isa(a,'PanelNumber'),bits=a.bits;else,bits=b.bits;end
        a=PanelNumber(a,bits);b=PanelNumber(b,bits);
        sh=max(a.shape,b.shape);assert(all(a.shape==sh|a.shape==1)&&all(b.shape==sh|b.shape==1),'Incompatible operand sizes.');
        if any(a.shape~=sh),a=repmat(a,sh./a.shape);end
        if prod(b.shape)~=1&&any(b.shape~=sh),b=repmat(b,sh./b.shape);end
        a.wire=panel_arithmetic(key,bits,a.wire,b.wire);
    end
    function a=catdim(d,varargin)
        z=find(cellfun(@(v)isa(v,'PanelNumber'),varargin),1);bits=varargin{z}.bits;
        n=0;indices=cell(size(varargin));ww=indices;
        for j=1:numel(varargin)
            a=PanelNumber(varargin{j},bits);m=prod(a.shape);indices{j}=reshape(n+(1:m),a.shape);ww{j}=a.wire;n=n+m;
        end
        i=cat(d,indices{:});w=vertcat(ww{:});a.wire=w(i(:),:);a.shape=size(i);
    end
end
end
