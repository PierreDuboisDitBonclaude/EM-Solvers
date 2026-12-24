function parts=axial_contour_expansion(x,a,rad,ang,L)
% Same contour and quadrature as the FP64 reference. Keep the two branch
% integrals, Cartesian rotation and PEC current in scaled arithmetic.
N=@(v)DrdAxialNumber(v,L);
k=N(a(1));eta=N(a(2));b=N(a(3));amp=N(a(4));
zf=N(a(5));z0=N(a(6));rc=N(a(7));g=N(a(8));
nr=size(rad,2);nh=size(ang,2);n=size(x,2);
parts=repmat({zeros(9*n,L)},1,4);
block=max(1,floor(8192/(8*nr*nh)));
for first=1:block:n
    ix=first:min(n,first+block-1);X=x(:,ix);
    paths=reshape(X(12:end,:),4,[]);
    keep=find(paths(2,:)~=0);
    j=repelem(keep(:),nr);idx=floor((j-1)/8)+1;
    ir=repmat((1:nr)',numel(keep),1);
    step=N(paths(4,j));direction=N(complex(paths(4,j),-paths(3,j)));
    branch=N(1-2*(mod(j-1,8)>=4));
    length=direction.*N(paths(2,j));
    r=N(paths(1,j))+length.*N(rad(1,ir));
    w=step.*length.*N(rad(2,ir));R=N(X(1,idx));Z=N(X(2,idx));
    root=sqrt(rc.*rc+g.*r.*r);z=z0+r.*r./(rc+root);slope=r./root;
    y=z-zf+1i.*b;F=sqrt(r.*r+y.*y);u=1./(k.*F);
    q1=u.*(1i+u);q2=1-1i.*u;A=1-q1+y.*q2./F;
    B=A+(3.*q1-1).*r.*(r+slope.*y)./(F.*F)-slope.*r.*q2./F;
    U=amp.*A./F;V=amp.*B./F;W=slope.*U;
    dz=Z-z;lateral=r-branch.*R;dist=sqrt(lateral.*lateral+dz.*dz);
    % The public contour kernel takes 4*pi as an FP64 constant.
    pref=-w.*r.*exp(-1i.*k.*(dist+F-1i.*b))./(4*pi);
    ii=repelem((1:numel(j))',nh);
    ia=repmat((1:nh)',numel(j),1);
    t=N(ang(1,ia));e=-1i.*t.*t./k;
    r=take(r,ii);R=take(R,ii);dist=take(dist,ii);dz=take(dz,ii);
    U=take(U,ii);V=take(V,ii);W=take(W,ii);branch=take(branch,ii);
    D=dist+e;delta=-e.*(2.*dist+e)./(2.*r.*R);
    cs=branch+delta;ss=-delta.*(2.*branch+delta);
    jac=branch.*2.*D.*(-2i.*t./k)./(R.*r.*sqrt(ss));
    weight=take(pref,ii).*jac.*N(ang(2,ia));
    fac=weight.*(1+1i.*k.*D)./(D.*D.*D);
    A=U+(V-U).*ss;B=V+(U-V).*ss;
    inv=1./(k.*D);q=inv.*(1i+inv);
    ee=1i.*k.*eta.*weight./D;proj=(R.*cs-r).*U+dz.*W;
    T=ee.*(3.*q-1)./(D.*D);G=ee.*(1-q);pr=proj.*cs+R.*V.*ss;
    total=@(v)sumGroups(v,idx(ii));
    h1=total(fac.*(dz.*A-(R-r.*cs).*W.*cs));
    h2=total(fac.*(r.*W.*ss+dz.*B));
    h3=total(fac.*(r.*V.*cs-R.*B));
    h4=total(G.*A+T.*pr.*(R-r.*cs));
    h5=-total(G.*B-T.*r.*ss.*(proj-R.*V.*cs));
    h6=total(G.*W.*cs+T.*dz.*pr);
    c=N(X(3,:));s=N(X(4,:));P=N(complex(X(8,:),X(9,:)));Q=N(complex(X(10,:),X(11,:)));
    Hx=c.*Q.*h2-s.*P.*h1;Hy=s.*Q.*h2+c.*P.*h1;Hz=Q.*h3;
    nx=N(X(5,:));ny=N(X(6,:));nz=N(X(7,:));
    [out{1:4}]=pack(c.*P.*h4-s.*Q.*h5,s.*P.*h4+c.*Q.*h5,P.*h6,Hx,Hy,Hz, ...
        2.*(ny.*Hz-nz.*Hy),2.*(nz.*Hx-nx.*Hz),2.*(nx.*Hy-ny.*Hx));
    rows=ix(:)+(0:8)*n;
    for h=1:4,parts{h}(rows(:),:)=out{h};end
end
end
