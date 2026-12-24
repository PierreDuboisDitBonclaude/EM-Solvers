function parts=bessel_expansion(items,id,nt,L,pattern,block)
% Scaled M reference. The eligibility test uses a preview, but neither the
% Fourier coefficients nor the observation phase may use preview currents.
assert(~isempty(which('DrdAxialNumber')),'Bessel:Path', ...
    'Add the sibling green_surface_transfer folder for the shared M arithmetic.');
N=@(v)DrdAxialNumber(v,L);
ns=numel(id);nr=max(id);
data=cellfun(N,items,'UniformOutput',false);
xyz=data{1};J=data{2};w=data{3};d=data{4};
k=data{5};f=data{6};mu=data{7};eta=data{8};radius=data{9};
x=take(xyz,1:ns);y=take(xyz,ns+(1:ns));rho=sqrt(x.*x+y.*y);
c=x./rho;s=y./rho;
jx=take(J,1:ns);jy=take(J,ns+(1:ns));jz=take(J,2*ns+(1:ns));
u=jx.*c+jy.*s;v=jy.*c-jx.*s;
for h=1:2
    phase=w.*(c-1i.*(2*h-3).*s);
    jr{h}=sumGroups(phase.*u,id);jp{h}=sumGroups(phase.*v,id);jv{h}=sumGroups(phase.*jz,id);
end
last=accumarray(id(:),(1:ns)',[],@max);
rho=take(rho,last);z=take(xyz,2*ns+last);
gain=-.5i.*f.*mu;
if ~pattern,gain=gain.*exp(-1i.*k.*radius)./radius;end
parts=repmat({zeros(9*nt,L)},1,4);
block=min(block,max(1,floor(8192/nr)));
for first=1:block:nt
    ix=(first:min(nt,first+block-1))';
    x=take(d,ix);y=take(d,ix+nt);dz=take(d,ix+2*nt);
    len=sqrt(x.*x+y.*y+dz.*dz);x=x./len;y=y./len;dz=dz./len;
    xy=sqrt(x.*x+y.*y);axis=xy.r(:,1)==0;
    den=replace(xy,axis,N(ones(nnz(axis),1)));
    c=replace(x./den,axis,N(ones(nnz(axis),1)));s=y./den;
    a=repelem((1:numel(ix))',nr);b=repmat((1:nr)',numel(ix),1);
    [j0,j1,j2]=bessel012(k.*take(xy,a).*take(rho,b),L);
    A=(j0-j2).*.5;B=(j0+j2).*.5i;
    W=exp(1i.*k.*take(dz,a).*take(z,b));
    X=N(0);Y=N(0);Z=N(0);
    for h=1:2
        m=2*h-3;F=W.*take(c+1i.*m.*s,a);
        jx=take(jr{h},b);jy=take(jp{h},b);
        X=X+sumGroups(F.*(A.*jx-m.*B.*jy),a);
        Y=Y+sumGroups(F.*(m.*B.*jx+A.*jy),a);
        Z=Z+sumGroups(F.*1i.*j1.*take(jv{h},b),a);
    end
    u=c.*X-s.*Y;v=s.*X+c.*Y;dot=u.*x+v.*y+Z.*dz;
    ex=gain.*(u-dot.*x);ey=gain.*(v-dot.*y);ez=gain.*(Z-dot.*dz);
    [out{1:4}]=pack(ex,ey,ez,(ez.*y-ey.*dz)./eta,(ex.*dz-ez.*x)./eta, ...
        (ey.*x-ex.*y)./eta,x,y,dz);
    rows=ix+(0:8)*nt;
    for h=1:4,parts{h}(rows(:),:)=out{h};end
end
end

function [j0,j1,j2]=bessel012(x,L)
% Miller descent avoids catastrophic cancellation of the power series.
% For large arguments use the Hankel series well before its least term.
N=@(v)DrdAxialNumber(v,L);
v=preview(x);small=x.r(:,1)~=0&v<96;large=v>=96;
j0=N(ones(size(v)));j1=N(zeros(size(v)));j2=j1;
if any(small)
    arg=take(x,small);t=N(ones(nnz(small),1));next=N(0);even=next;
    factor=2./arg;
    for j=2*ceil(max(v(small)))+40*L:-1:1
        if mod(j,2)==0,even=even+t;end
        if j==2,two=t;end
        prev=j.*factor.*t-next;next=t;t=prev;
    end
    norm=t+2.*even;
    j0=replace(j0,small,t./norm);j1=replace(j1,small,next./norm);j2=replace(j2,small,two./norm);
end
if any(large)
    arg=take(x,large);w=exp(1i.*arg);c=w;s=w;
    c.i(:)=0;s.r=w.i;s.i(:)=0;
    den=sqrt(fullpi(x).*arg);
    a=hankel(0,arg,c+s,s-c,L)./den;b=hankel(1,arg,s-c,-c-s,L)./den;
    j0=replace(j0,large,a);j1=replace(j1,large,b);j2=replace(j2,large,2.*b./arg-a);
end
end

function result=hankel(m,x,c,s,L)
terms=[24 56 0 160];p=DrdAxialNumber(1,L);q=DrdAxialNumber(0,L);a=p;
for j=1:terms(L)
    a=a.*(4*m*m-(2*j-1)^2)./((8*j).*x);
    if mod(j,2),q=q+(-1)^floor(j/2).*a;else,p=p+(-1)^(j/2).*a;end
end
result=c.*p-s.*q;
end
