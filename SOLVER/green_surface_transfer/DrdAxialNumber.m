classdef DrdAxialNumber
% Vectorised M reference for both axial solvers. Each row represents one
% number. Real and imaginary parts have independent base-2 exponents.
% The last column stores that exponent, the preceding 1/2/4 columns are
% the non-overlapping terms, largest first. No native arithmetic required.
properties
    r
    i
end
methods
    function a=DrdAxialNumber(v,L)
        if nargin==0,return;end
        if isstruct(v)
            a.r=readparts(v.real_components,v.real_exponent2,L);
            a.i=readparts(v.imag_components,v.imag_exponent2,L);
        else
            a.r=number(real(v(:)),L);
            a.i=number(imag(v(:)),L);
        end
    end
    function a=take(a,j)
        a.r=a.r(j,:);a.i=a.i(j,:);
    end
    function a=replace(a,j,b)
        a.r(j,:)=b.r;a.i(j,:)=b.i;
    end
    function a=plus(a,b)
        [a,b]=coerce(a,b);
        a.r=add(a.r,b.r);a.i=add(a.i,b.i);
    end
    function a=uminus(a)
        a.r=neg(a.r);a.i=neg(a.i);
    end
    function a=minus(a,b)
        a=a+(-b);
    end
    function a=conj(a)
        a.i=neg(a.i);
    end
    function a=times(a,b)
        [a,b]=coerce(a,b);
        if ~any(b.i(:,1))
            a.r=mul(a.r,b.r);a.i=mul(a.i,b.r);
        elseif ~any(a.i(:,1))
            a.i=mul(a.r,b.i);a.r=mul(a.r,b.r);
        else
            r=add(mul(a.r,b.r),neg(mul(a.i,b.i)));
            a.i=add(mul(a.i,b.r),mul(a.r,b.i));a.r=r;
        end
    end
    function a=rdivide(a,b)
        [a,b]=coerce(a,b);
        if ~any(b.i(:,1))
            den=b.r;
        else
            den=add(mul(b.r,b.r),mul(b.i,b.i));
            a=a.*conj(b);
        end
        a.r=divide(a.r,den);a.i=divide(a.i,den);
    end
    function a=sqrt(a)
        if ~any(a.i(:,1))&&all(a.r(:,1)>=0)
            a.r=root(a.r);return
        end
        % Principal root without subtracting nearly equal magnitudes.
        x=a.r;y=a.i;negative=x(:,1)<0;
        x(negative,:)=neg(x(negative,:));
        d=add(root(add(mul(x,x),mul(y,y))),x);
        d(:,end)=d(:,end)-1;
        u=root(d);v=u;v(:,end)=v(:,end)+1;
        zero=u(:,1)==0;v(zero,1)=1;
        v=divide(y,v);
        flip=negative&y(:,1)<0;
        u(flip,:)=neg(u(flip,:));v(flip,:)=neg(v(flip,:));
        a.r=u;a.i=v;a.r(negative,:)=v(negative,:);a.i(negative,:)=u(negative,:);
    end
    function a=exp(a)
        [c,s]=trig(a.i);
        if any(a.r(:,1))
            m=exponential(a.r);c=mul(m,c);s=mul(m,s);
        end
        a.r=c;a.i=s;
    end
    function a=sumGroups(a,id)
        % Pairwise reduction, including nonuniform and unsorted ring IDs.
        [id,k]=sort(id(:));a=take(a,k);
        while numel(id)>1
            first=[true;diff(id)~=0];idx=(1:numel(id))';
            odd=mod(idx-cummax(idx.*first),2)==1;
            if ~any(odd),break;end
            ii=find(odd);
            a=replace(a,ii-1,take(a,ii-1)+take(a,ii));
            id=id(~odd);a=take(a,~odd);
        end
    end
    function v=preview(a)
        v=pow2(a.r(:,1),a.r(:,end));
    end
    function [r,i,re,ie]=pack(a,varargin)
        r=a.r;i=a.i;
        for j=1:numel(varargin)
            r=[r;varargin{j}.r];i=[i;varargin{j}.i];
        end
        assert(all(isfinite(r(:)))&&all(isfinite(i(:))),'Axial:Range','Invalid M-code expansion.');
        re=repmat(r(:,end),1,size(r,2)-1);ie=repmat(i(:,end),1,size(i,2)-1);
        r=r(:,1:end-1);i=i(:,1:end-1);
    end
    function a=fullpi(a)
        a.r=constant('pi',size(a.r,2)-1);a.i=zeros(size(a.r));
    end
end
end

function [a,b]=coerce(a,b)
if ~isa(a,'DrdAxialNumber'),a=DrdAxialNumber(a,size(b.r,2)-1);end
if ~isa(b,'DrdAxialNumber'),b=DrdAxialNumber(b,size(a.r,2)-1);end
end

function a=number(x,L)
[m,e]=log2(x);a=[m zeros(numel(x),L-1) e];
end

function a=constant(which,L)
if strcmp(which,'pi')
    v=[3.141592653589793116 1.224646799147353207e-16 -2.994769809718339666e-33 1.112454220863365282e-49];
else
    v=[0.693147180559945309 2.319046813846299558e-17 5.707708438416212066e-34 -3.582432210601811424e-50];
end
a=normal(v(1:L),0);
end

function a=readparts(c,e,L)
a=number(c(:,1),L);a(:,end)=a(:,end)+e(:,1);
for j=2:size(c,2)
    if ~any(c(:,j)),continue;end
    b=number(c(:,j),L);b(:,end)=b(:,end)+e(:,j);a=add(a,b);
end
end

function a=neg(a)
a(:,1:end-1)=-a(:,1:end-1);
end

function a=normal(c,e)
L=size(c,2);
for k=1:L-1
    for j=L-1:-1:k
        [c(:,j),c(:,j+1)]=twoSum(c(:,j),c(:,j+1));
    end
end
[m,d]=log2(c(:,1));e=e+d;e(m==0)=0;
a=[m c(:,2:end).*pow2(-d) e];
end

function [s,e]=twoSum(a,b)
s=a+b;v=s-a;e=(a-(s-v))+(b-v);
end

function c=insert(c,t,k)
for j=k:size(c,2)
    [c(:,j),t]=twoSum(c(:,j),t);
end
end

function c=add(a,b)
ea=a(:,end);eb=b(:,end);
ea(a(:,1)==0)=-inf;eb(b(:,1)==0)=-inf;
e=max(ea,eb);e(~isfinite(e))=0;
u=a(:,1:end-1).*pow2(ea-e);v=b(:,1:end-1).*pow2(eb-e);
for j=1:size(v,2),u=insert(u,v(:,j),j);end
c=normal(u,e);
end

function c=mul(a,b)
L=size(a,2)-1;e=a(:,end)+b(:,end);
if L==1,c=number(a(:,1).*b(:,1),1);c(:,2)=c(:,2)+e;return;end
if ~any(a(:,1))||~any(b(:,1)),c=zeros(numel(e),L+1);return;end
% Dekker split of normalised mantissas avoids overflow in the splitter.
u=a(:,1:L);v=b(:,1:L);
s=134217729*u;h=s-(s-u);l=u-h;
s=134217729*v;g=s-(s-v);f=v-g;
w=zeros(numel(e),L);
for k=1:L
    for j=1:k
        t=k+1-j;p=u(:,j).*v(:,t);w=insert(w,p,k);
        if k<L
            err=((h(:,j).*g(:,t)-p)+h(:,j).*f(:,t)+l(:,j).*g(:,t))+l(:,j).*f(:,t);
            w=insert(w,err,k+1);
        end
    end
end
c=normal(w,e);
end

function c=divide(a,b)
assert(all(b(:,1)~=0),'Axial:Divide','Zero denominator in axial arithmetic.');
L=size(a,2)-1;
if L==1
    c=number(a(:,1)./b(:,1),1);c(:,end)=c(:,end)+a(:,end)-b(:,end);return
end
c=zeros(max(size(a,1),size(b,1)),L+1);
if ~any(a(:,1)),return;end
for j=1:L+1
    q=number(a(:,1)./b(:,1),L);q(:,end)=q(:,end)+a(:,end)-b(:,end);
    c=add(c,q);
    if j<=L,a=add(a,neg(mul(q,b)));end
end
end

function y=root(x)
L=size(x,2)-1;zero=x(:,1)==0;
x(zero,1)=1;e=floor(x(:,end)/2);x(:,end)=x(:,end)-2*e;
y=number(sqrt(pow2(x(:,1),x(:,end))),L);
for j=1:log2(L)
    y=add(y,divide(x,y));y(:,end)=y(:,end)-1;
end
y(:,end)=y(:,end)+e;y(zero,:)=0;
end

function [c,s]=trig(x)
L=size(x,2)-1;v=pow2(x(:,1),x(:,end));
assert(all(abs(v)<=2^40),'Axial:Phase','Phase exceeds the supported reduction range.');
if L==1
    c=number(cos(v),1);s=number(sin(v),1);
    tiny=x(:,end)<-40;s(tiny,:)=x(tiny,:);return
end
q=round(v/(pi/2));p=constant('pi',L);p(end)=p(end)-1;
t=add(x,neg(mul(number(q,L),p)));
% Taylor on [-pi/4,pi/4]. Use exact integer denominators.
u=neg(mul(t,t));c=number(ones(size(q)),L);s=t;dc=c;ds=s;
for j=1:(9+6*L)
    dc=divide(mul(dc,u),number((2*j-1)*(2*j),L));
    ds=divide(mul(ds,u),number((2*j+1)*(2*j),L));
    c=add(c,dc);s=add(s,ds);
end
odd=mod(q,2)==1;tmp=c(odd,:);c(odd,:)=s(odd,:);s(odd,:)=tmp;
k=mod(q,4);flip=k==1|k==2;c(flip,:)=neg(c(flip,:));
flip=k>=2;s(flip,:)=neg(s(flip,:));
end

function y=exponential(x)
L=size(x,2)-1;q=round(pow2(x(:,1),x(:,end))/log(2));
assert(all(abs(q)<=2^30),'Axial:Range','Invalid damping exponent.');
t=add(x,neg(mul(number(q,L),constant('log2',L))));
if L==1
    y=number(exp(pow2(t(:,1),t(:,2))),1);
else
    y=number(ones(size(q)),L);a=y;
    for j=1:(16+9*L)
        a=divide(mul(a,t),number(j,L));y=add(y,a);
    end
end
y(:,end)=y(:,end)+q;
end
