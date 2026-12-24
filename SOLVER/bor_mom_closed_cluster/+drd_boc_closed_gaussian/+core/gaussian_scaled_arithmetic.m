function v = gaussian_scaled_arithmetic(op, varargin)
%DIRECT_SCALED_ARITHMETIC Scalar real expansions with independent binary scale.
switch op
    case 'pi'
        n=varargin{1};
        c=[3.141592653589793116,1.224646799147353207e-16,-2.994769809718339666e-33,1.112454220863365282e-49];
        v=normalize(c(1:n),0);
    case 'log2_constant'
        n=varargin{1};
        c=[6.931471805599452862e-1,2.319046813846299558e-17,5.707708438416212066e-34,-3.582432210601811423e-50];
        v=normalize(c(1:n),0);
    case 'atan2'
        y=varargin{1}; x=varargin{2}; n=numel(x.c);
        if ~any(x.c) && ~any(y.c), v=x; return; end
        e=max(x.e,y.e);
        if ~any(x.c), e=y.e; elseif ~any(y.c), e=x.e; end
        v=drd_boc_closed_gaussian.core.gaussian_scaled_arithmetic('number',atan2(pow2(y.c(1),y.e-e),pow2(x.c(1),x.e-e)),n);
        for k=1:n+2
            cs=drd_boc_closed_gaussian.core.gaussian_scaled_arithmetic('cis',v);
            numerator=add(multiply(y,cs{1}),drd_boc_closed_gaussian.core.gaussian_scaled_arithmetic('negate',multiply(x,cs{2})));
            denominator=add(multiply(x,cs{1}),multiply(y,cs{2}));
            v=add(v,divide(numerator,denominator));
        end
    case 'exp'
        a=varargin{1}; n=numel(a.c);
        e=floor(drd_boc_closed_gaussian.core.gaussian_scaled_arithmetic('double',a)/log(2));
        assert(isfinite(e) && abs(e)<=2^30,'direct_precision:ExponentRange','Exponential scale is outside the canonical exponent range.');
        r=add(a,drd_boc_closed_gaussian.core.gaussian_scaled_arithmetic('negate',multiply(drd_boc_closed_gaussian.core.gaussian_scaled_arithmetic('log2_constant',n),drd_boc_closed_gaussian.core.gaussian_scaled_arithmetic('number',e,n))));
        term=drd_boc_closed_gaussian.core.gaussian_scaled_arithmetic('number',1,n); v=term;
        for k=1:24+14*n
            term=divide(multiply(term,r),drd_boc_closed_gaussian.core.gaussian_scaled_arithmetic('number',k,n));
            v=add(v,term);
        end
        v.e=v.e+e;
    case 'log'
        a=varargin{1}; n=numel(a.c);
        assert(a.c(1)>0,'direct_precision:Log','Logarithm requires a positive input.');
        e=a.e; a.e=0; one=drd_boc_closed_gaussian.core.gaussian_scaled_arithmetic('number',1,n);
        z=divide(add(a,drd_boc_closed_gaussian.core.gaussian_scaled_arithmetic('negate',one)),add(a,one));
        z2=multiply(z,z); term=z; v=z;
        for k=1:30+25*n
            term=multiply(term,z2);
            v=add(v,divide(term,drd_boc_closed_gaussian.core.gaussian_scaled_arithmetic('number',2*k+1,n)));
        end
        v=add(multiply(drd_boc_closed_gaussian.core.gaussian_scaled_arithmetic('number',2,n),v), ...
            multiply(drd_boc_closed_gaussian.core.gaussian_scaled_arithmetic('number',e,n),drd_boc_closed_gaussian.core.gaussian_scaled_arithmetic('log2_constant',n)));
    case 'number'
        v = normalize([double(varargin{1}),zeros(1,varargin{2}-1)],0);
    case 'load'
        p=varargin{1}; index=varargin{2}; n=varargin{3}; part=varargin{4};
        c=p.([part '_components'])(index,:); e=p.([part '_exponent2'])(index,:);
        v=normalize(zeros(1,n),0);
        for j=1:numel(c)
            t=normalize([c(j),zeros(1,n-1)],e(j)); v=add(v,t);
        end
    case 'add', v=add(varargin{1},varargin{2});
    case 'negate', v=varargin{1}; v.c=-v.c;
    case 'subtract', b=varargin{2}; b.c=-b.c; v=add(varargin{1},b);
    case 'multiply', v=multiply(varargin{1},varargin{2});
    case 'divide', v=divide(varargin{1},varargin{2});
    case 'sqrt'
        a=varargin{1}; assert(a.c(1)>=0,'direct_precision:Sqrt','Negative square root.');
        if a.c(1)==0, v=a; return; end
        e=2*floor(a.e/2); b=a; b.e=a.e-e;
        v=normalize([sqrt(pow2(b.c(1),b.e)),zeros(1,numel(a.c)-1)],0);
        half=normalize([0.5,zeros(1,numel(a.c)-1)],0);
        for k=1:ceil(log2(numel(a.c)))+2
            v=multiply(half,add(v,divide(b,v)));
        end
        v.e=v.e+e/2;
    case 'cis'
        a=varargin{1}; n=numel(a.c);
        if ~any(a.c)
            v={normalize([1,zeros(1,n-1)],0),a}; return;
        end
        angle=pow2(sum(a.c),a.e);
        assert(isfinite(angle) && abs(angle)<=2^40,'direct_precision:PhaseRange', ...
            'M-code phase reduction supports |phase| <= 2^40; use native MPFR for larger phases.');
        if n==1
            if a.e < -40
                v={normalize(1,0),a}; return;
            end
            v={normalize(cos(angle),0),normalize(sin(angle),0)}; return;
        end
        pi2=[1.570796326794896558,6.123233995736766036e-17,-1.497384904859169833e-33,5.562271104316826408e-50];
        q=round(angle/pi2(1)); p=normalize(pi2(1:n),0);
        t=multiply(p,normalize([-q,zeros(1,n-1)],0)); r=add(a,t);
        r2=multiply(r,r); r2.c=-r2.c;
        s=r; st=r; c=normalize([1,zeros(1,n-1)],0); ct=c;
        for k=1:18+12*n
            st=divide(multiply(st,r2),normalize([(2*k)*(2*k+1),zeros(1,n-1)],0));
            ct=divide(multiply(ct,r2),normalize([(2*k-1)*(2*k),zeros(1,n-1)],0));
            s=add(s,st); c=add(c,ct);
        end
        switch mod(q,4)
            case 0, v={c,s};
            case 1, s.c=-s.c; v={s,c};
            case 2, s.c=-s.c; c.c=-c.c; v={c,s};
            case 3, c.c=-c.c; v={s,c};
        end
    case 'store'
        a=varargin{1}; c=pow2(a.c,a.e);
        if all(isfinite(c)) && all(pow2(c,-a.e)==a.c)
            v={c,zeros(size(c))};
        else
            v={a.c,repmat(a.e,size(a.c))};
        end
    case 'double', a=varargin{1}; v=pow2(sum(a.c),a.e);
    otherwise, error('direct_precision:Arithmetic','Unknown operation.');
end
end

function v=normalize(c,e)
c=distill(c,numel(c));
first=find(c~=0,1);
if isempty(first), v=struct('c',zeros(size(c)),'e',0); return; end
[~,shift]=log2(abs(c(first)));
v=struct('c',pow2(c,-shift),'e',e+shift);
end

function v=add(a,b)
if ~any(a.c), v=b; return; end
if ~any(b.c), v=a; return; end
if a.e<b.e, t=a; a=b; b=t; end
d=a.e-b.e;
if d>1074, v=a; return; end
v=normalize(distill([a.c,pow2(b.c,-d)],numel(a.c)),a.e);
end

function v=multiply(a,b)
n=numel(a.c);
if n==1, v=normalize(a.c*b.c,a.e+b.e); return; end
terms=zeros(1,2*n*n); t=0;
for j=1:n
    for k=1:n
        x=a.c(j); y=b.c(k); p=x*y;
        sx=134217729*x; xh=sx-(sx-x); xl=x-xh;
        sy=134217729*y; yh=sy-(sy-y); yl=y-yh;
        err=((xh*yh-p)+xh*yl+xl*yh)+xl*yl;
        t=t+1; terms(t)=p; t=t+1; terms(t)=err;
    end
end
v=normalize(distill(terms,n),a.e+b.e);
end

function v=divide(a,b)
assert(any(b.c),'direct_precision:Divide','Division by zero.');
n=numel(a.c); exponent=a.e-b.e; a.e=0; b.e=0;
v=normalize(zeros(1,n),0);
for k=1:n+1
    q=pow2(a.c(1),a.e)/b.c(1);
    term=normalize([q,zeros(1,n-1)],0);
    v=add(v,term); product=multiply(term,b); product.c=-product.c; a=add(a,product);
end
v.e=v.e+exponent;
end

function c=distill(terms,n)
c=zeros(1,n);
for t=terms
    for j=1:n
        s=c(j)+t; bv=s-c(j); t=(c(j)-(s-bv))+(t-bv); c(j)=s;
    end
end
for pass=1:n
    for j=1:n-1
        a=c(j); b=c(j+1); s=a+b; bv=s-a;
        c(j)=s; c(j+1)=(a-(s-bv))+(b-bv);
    end
end
end
