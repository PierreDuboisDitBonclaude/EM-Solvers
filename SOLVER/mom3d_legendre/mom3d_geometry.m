function out=mom3d_geometry(action,varargin)
% Geometry only. Patch controls are ordered u-fast on [-1,1]^2; units metres.
switch action
 case 'reflector'
    m=varargin{1};nr=varargin{2};np=varargin{3};g=varargin{4};
    integer(nr,1);integer(np,3);integer(g,1);q=m.profile_rho_z_m;
    assert(size(q,2)==2&&size(q,1)>=2&&all(isfinite(q(:)))&&all(q(:,1)>=0),'Invalid meridian [rho,z].');
    a=[0;cumsum(hypot(diff(q(:,1)),diff(q(:,2))))];assert(all(diff(a)>0),'Duplicate meridian point.');
    if isfield(m,'ring_parameters'),rr=m.ring_parameters(:).';assert(rr(1)==0&&rr(end)==1&&all(diff(rr)>0),'Invalid ring parameters.');
    else,rr=linspace(0,1,nr+1);end
    rr=rr*a(end);out={};f=eye(3);d=[0 0 0];
    if isfield(m,'rotation'),f=m.rotation;end;if isfield(m,'translation'),d=m.translation;end
    assert(isequal(size(f),[3 3])&&norm(f.'*f-eye(3),'fro')<1e-10&&det(f)>0&&numel(d)==3,'Invalid rigid transform.');
    for i=1:numel(rr)-1
        axis0=i==1&&q(1,1)==0;axis1=i==numel(rr)-1&&q(end,1)==0;
        assert(~(axis0&&axis1),'Subdivide the pole-to-pole interval.');
        for j=0:np-1
            % Splitting all parents matches the two half-edges of every polar triangle.
            if axis0||axis1
                v=[0 0;1 0;0 1];center=mean(v);idx=[1 2 3 1 2];
                for h=1:3
                    i0=idx(h);i1=idx(h+1);i2=idx(h+2);
                    par=[v(i0,:);(v(i0,:)+v(i1,:))/2;center;(v(i0,:)+v(i2,:))/2];
                    [u,w]=grid(g);bc=bilinear(par,u,w);t=sum(bc,2);ang=bc(:,2)./max(t,eps);
                    if axis1,t=1-t;end
                    pp=mapped(t,ang);pp.chart.par=par;pp.chart.kind='polar';pp.chart.reversed=axis1;out{end+1}=pp;
                end
            else
                for b=0:1,for c=0:1
                    [u,w]=grid(g);pp=mapped((u+1)/4+b/2,(w+1)/4+c/2);pp.chart.par=[b c]/2;pp.chart.kind='sector';out{end+1}=pp;
                end,end
            end
        end
    end
 case 'aperture'
    if isempty(which('RotationalSymmetricEvaluate')),addpath(fullfile(fileparts(fileparts(fileparts(mfilename('fullpath')))),'ANTENNA GEOMETRY'));end
    ref=varargin{1};frame=varargin{2};nr=varargin{3};np=varargin{4};g=varargin{5};
    raw=ref.rim.outer;axes0=reshape(raw.semi_axes_m,1,2);co=reshape(raw.center_xy_m,1,2);ang=raw.rotation_deg;
    ri=0;ci=co;lo=0;if ~strcmp(ref.rim.inner.kind,'none')
        assert(strcmp(ref.rim.inner.kind,'circle'),'Unsupported hole contour.');ri=ref.rim.inner.radius_m;ci=reshape(ref.rim.inner.center_xy_m,1,2);lo=.5;
    end
    proto=struct('id',ref.id,'profile_rho_z_m',[lo 0;1 0]);out=mom3d_geometry('reflector',proto,nr,np,g);
    [ua,va]=grid(g);
    for k=1:numel(out)
        p0=out{k};p0.chart=struct('kind','aperture','range',[-1 1 -1 1],'unit',p0.chart,'ref',ref,'axes',axes0,'outer_center',co,'inner_center',ci, ...
            'inner_radius',ri,'inner_chart',lo,'angle',ang,'rotation',frame.rotation_to_global,'origin',reshape(frame.translation_to_global_m,1,3));
        p0.ctrl=chart(p0,ua,va);out{k}=p0;
    end
 case 'sphere'
    rad=varargin{1};n=varargin{2};g=varargin{3};integer(n,1);integer(g,1);assert(rad>0);
    out={};[u,w]=grid(g);
    for k=1:3,for sign=[-1 1],for i=1:n,for j=1:n
        xyz=zeros(numel(u),3);xyz(:,k)=sign;xyz(:,mod(k,3)+1)=-1+(2*(i-1)+u+1)/n;
        xyz(:,mod(k+1,3)+1)=sign*(-1+(2*(j-1)+w+1)/n);
        pp=patch(rad*xyz./sqrt(sum(xyz.^2,2)),g,1);pp.chart=struct('kind','sphere','range',[-1 1 -1 1],'radius',rad,'corners',xyz([1 g+1 (g+1)^2 g*(g+1)+1],:));out{end+1}=pp;
    end,end,end,end
 case 'facets'
    xyz=varargin{1};faces=varargin{2};owner=1;if numel(varargin)>2,owner=varargin{3};end
    assert(size(xyz,2)==3&&all(isfinite(xyz(:))));if ~iscell(faces),faces=num2cell(faces,2);end
    out={};mixed=any(cellfun(@numel,faces)==3);
    for j=1:numel(faces)
        ids=faces{j};assert(ismember(numel(ids),[3 4])&&numel(unique(ids))==numel(ids));v=xyz(ids,:);nv=size(v,1);
        if ~mixed,out{end+1}=patch(v([1 2 4 3],:),1,owner);continue;end
        for i=1:nv
            c=[v(i,:);.5*(v(i,:)+v(mod(i,nv)+1,:));mean(v);.5*(v(i,:)+v(mod(i-2,nv)+1,:))];
            out{end+1}=patch(c([1 2 4 3],:),1,owner);
        end
    end
 case 'eval'
    [x,ru,rv]=evaluate(varargin{:});out={x,ru,rv};
 case 'chart'
    out=chart(varargin{:});
 case 'edges'
    out=edges(varargin{1});
 case 'refine'
    P=varargin{1};marked=varargin{2};top=edges(P);split=false(max(top.id(:)),1);
    split(top.id(marked,:))=true;
    while true
        before=split;for pair={[1 3],[2 4]}
            e=top.id(:,pair{1});k=split(e(:,1))|split(e(:,2));split(e(k,:))=true;
        end
        if isequal(before,split),break;end
    end
    out={};
    for j=1:numel(P)
        old=P{j};U=[-1 1];V=U;if split(top.id(j,1)),U=[-1 0 1];end;if split(top.id(j,2)),V=[-1 0 1];end
        [u,v]=grid(old.g);
        for i=1:numel(U)-1,for l=1:numel(V)-1
            pp=old;uu=U(i)+(u+1)*diff(U(i:i+1))/2;vv=V(l)+(v+1)*diff(V(l:l+1))/2;
            if isfield(old,'chart')
                pp.ctrl=chart(old,uu,vv);r0=old.chart.range;
                pp.chart.range=[r0(1)+(1+U(i:i+1))*diff(r0(1:2))/2 r0(3)+(1+V(l:l+1))*diff(r0(3:4))/2];
            else,pp.ctrl=evaluate(old,uu,vv);end
            out{end+1}=pp;
        end,end
    end
 otherwise,error('MoM3D:Geometry','Unknown geometry operation.');
end
    function pp=mapped(t,ang)
        s=rr(i)+t*(rr(i+1)-rr(i));rz=interp1(a,q,s,'pchip');ph=2*pi*(j+ang)/np;
        xyz=[rz(:,1).*cos(ph),rz(:,1).*sin(ph),rz(:,2)]*f.'+reshape(d,1,3);
        pp=patch(xyz,g,m.id);pp.chart=struct('range',[-1 1 -1 1],'s',rr(i:i+1),'arc',a,'profile',q,'phi',2*pi*[j,j+1]/np,'rotation',f,'origin',reshape(d,1,3));
    end
end
function integer(x,lo)
assert(isscalar(x)&&isfinite(x)&&x==fix(x)&&x>=lo,'Invalid integer geometry resolution.');
end
function p=patch(x,g,id)
p=struct('ctrl',x,'g',g,'owner',id);
end
function [u,v]=grid(g)
[u,v]=ndgrid(linspace(-1,1,g+1));u=u(:);v=v(:);
end
function x=bilinear(v,u,w)
x=[(1-u).*(1-w),(1+u).*(1-w),(1+u).*(1+w),(1-u).*(1+w)]*v/4;
end
function x=chart(p,u,v)
if ~isfield(p,'chart'),x=evaluate(p,u,v);return;end
c=p.chart;r=c.range;u=r(1)+(u(:)+1)*diff(r(1:2))/2;v=r(3)+(v(:)+1)*diff(r(3:4))/2;
if strcmp(c.kind,'sphere'),x=bilinear(c.corners,u,v);x=c.radius*x./sqrt(sum(x.^2,2));return;end
if strcmp(c.kind,'aperture')
    unit=chart(struct('chart',c.unit),u,v);rho=hypot(unit(:,1),unit(:,2));h=atan2(unit(:,2),unit(:,1));e=[cos(h) sin(h)];
    rot=[cosd(c.angle) -sind(c.angle);sind(c.angle) cosd(c.angle)];
    er=(e*rot)./c.axes;origin=((c.inner_center-c.outer_center)*rot)./c.axes;
    a=sum(er.^2,2);b=er*origin.';cc=sum(origin.^2)-1;assert(cc<0,'The chart origin must lie inside the outer ellipse.');
    ro=(-b+sqrt(b.^2-a*cc))./a;assert(all(ro>c.inner_radius),'Hole hits the outer rim.');
    t=(rho-c.inner_chart)/(1-c.inner_chart);xy=c.inner_center+(c.inner_radius+t.*(ro-c.inner_radius)).*e;
    z=RotationalSymmetricEvaluate(c.ref,hypot(xy(:,1),xy(:,2)));x=[xy z]*c.rotation.'+c.origin;return;
end
if strcmp(c.kind,'polar')
    b=bilinear(c.par,u,v);t=sum(b,2);ph=b(:,2)./max(t,eps);if c.reversed,t=1-t;end
else,t=(u+1)/4+c.par(1);ph=(v+1)/4+c.par(2);end
rz=interp1(c.arc,c.profile,c.s(1)+t*diff(c.s),'pchip');h=c.phi(1)+ph*diff(c.phi);
x=[rz(:,1).*cos(h) rz(:,1).*sin(h) rz(:,2)]*c.rotation.'+c.origin;
end
function [x,ru,rv]=evaluate(p,u,v)
u=u(:);v=v(:);g=p.g;assert(numel(u)==numel(v)&&size(p.ctrl,1)==(g+1)^2);
% Only the interpolation tables depend on the rule; the geometry is never cached.
persistent rg U V A B C D
small=isa(u,'double')&&isa(v,'double')&&numel(u)*(g+1)<=8192;
if small&&isequal(rg,g)&&isequal(U,u)&&isequal(V,v)
    a=A;b=B;c=C;d=D;
else
    [a,b]=lag(u,g);[c,d]=lag(v,g);
    if small,rg=g;U=u;V=v;A=a;B=b;C=c;D=d;end
end
x=zeros(numel(u),3);ru=x;rv=x;
for k=1:3
    z=reshape(p.ctrl(:,k),g+1,g+1);x(:,k)=sum((a*z).*c,2);
    ru(:,k)=sum((b*z).*c,2);rv(:,k)=sum((a*z).*d,2);
end
end
function [L,D]=lag(t,g)
s=linspace(-1,1,g+1);L=ones(numel(t),g+1);D=zeros(size(L));
for i=1:g+1,for j=[1:i-1 i+1:g+1]
    d=(t-s(j))/(s(i)-s(j));D(:,i)=D(:,i).*d+L(:,i)/(s(i)-s(j));L(:,i)=L(:,i).*d;
end,end
end
function T=edges(P)
nf=numel(P);assert(nf>0);xyz=zeros(4*nf,3);owners=zeros(nf,1);ids={};
for i=1:nf
    a=P{i};n=a.g+1;xyz(4*i-3:4*i,:)=a.ctrl([1 n n*n n*(n-1)+1],:);
    idx=find(cellfun(@(s)isequal(s,a.owner),ids),1);if isempty(idx),ids{end+1}=a.owner;idx=numel(ids);end;owners(i)=idx;
end
scale=max(max(xyz)-min(xyz));assert(scale>0&&all(isfinite(xyz(:))));tol=1e-10*scale;
iv=weld_vertices(xyz,kron(owners,ones(4,1)),tol);v=reshape(iv,4,[]).';
% Direction of increasing transverse parameter (not boundary circulation).
aa=v(:,[1 2 4 1]);bb=v(:,[2 3 3 4]);assert(all(aa(:)~=bb(:)),'Collapsed quadrilateral edge.');
[~,~,e]=unique(sort([aa(:) bb(:)],2),'rows');e=reshape(e,nf,4);ne=max(e(:));
count=accumarray(e(:),1);assert(all(count<=2),'Nonmanifold edge.');occ=accumarray(e(:),(1:numel(e)).',[ne 1],@min);
T=struct('id',e,'first',occ,'count',count,'reverse',aa>bb,'owner',owners,'vertex',v);
% Matching endpoints alone do not guarantee a conforming curved seam.
% At its own Lagrange nodes a patch returns its control points exactly.
degree=cellfun(@(p)p.g,P(:));nodes=cell(max(degree),1);symmetric=false(max(degree),1);
for g=reshape(unique(degree),1,[])
    n=g+1;nodes{g}=[1:n;n:n:n*n;n*(n-1)+(1:n);1:n:n*n];s=linspace(-1,1,n);
    symmetric(g)=isequal(s,-fliplr(s));
end
j=find((1:numel(e)).'~=occ(e(:)));mate=occ(e(j));
[f1,l1]=ind2sub(size(e),j);[f2,l2]=ind2sub(size(e),mate);
flip=T.reverse(j)~=T.reverse(mate);
% Batch seams of equal degree, keeping temporary storage bounded.
nodal=degree(f1)==degree(f2)&(~flip|symmetric(degree(f1)));
for g=reshape(unique(degree(f1(nodal))),1,[])
    n=g+1;node=nodes{g};pairs=find(nodal&degree(f1)==g);
    for k=1:4096:numel(pairs)
        i=pairs(k:min(k+4095,end));a=node(l1(i),:);b=node(l2(i),:);rev=flip(i);
        [patches,~,localid]=unique([f1(i);f2(i)]);
        ctrl=cellfun(@(p)p.ctrl,P(patches),'UniformOutput',false);ctrl=vertcat(ctrl{:});
        b(rev,:)=b(rev,end:-1:1);
        a=a+(localid(1:numel(i))-1)*n^2;b=b+(localid(numel(i)+1:end)-1)*n^2;
        dx=ctrl(a(:),:)-ctrl(b(:),:);
        assert(all(sqrt(sum(dx.^2,2))<5*tol),'Nonconforming curved seam.');
    end
end
for i=reshape(find(~nodal),1,[])
    s=linspace(-1,1,max(degree(f1(i)),degree(f2(i)))+1).';t=s;if flip(i),t=-s;end
    x=edgepts(P{f1(i)},l1(i),s);y=edgepts(P{f2(i)},l2(i),t);
    assert(max(sqrt(sum((x-y).^2,2)))<5*tol,'Nonconforming curved seam.');
end
end
function iv=weld_vertices(xyz,owner,tol)
% Keep the old numbering when possible. An identical seam may straddle a
% rounding boundary. Eight shifted grids cover every pair within tolerance.
x=xyz-min(xyz);[~,~,iv]=unique([round(x/tol),owner],'rows');
[~,ix]=unique([x,owner],'rows');x=x(ix,:);owners=owner(ix);old=iv(ix);n=numel(old);
if n<2,return;end
left={};right={};
for o=0:7
    shift=[bitget(o,1) bitget(o,2) bitget(o,3)]*.5;
    [keys,ord]=sortrows([floor(x/(2*tol)+shift),owners]);gap=1;
    while gap<n
        h=find(all(keys(1:end-gap,:)==keys(1+gap:end,:),2));if isempty(h),break;end
        i=ord(h);j=ord(h+gap);keep=old(i)~=old(j)&sum((x(i,:)-x(j,:)).^2,2)<=tol^2;
        if any(keep),left{end+1}=old(i(keep));right{end+1}=old(j(keep));end
        gap=gap+1;
    end
end
if isempty(left),return;end
m=max(iv);a=vertcat(left{:});b=vertcat(right{:});G=sparse([a;b],[b;a],ones(2*numel(a),1),m,m)+speye(m);
[p,~,blocks,~]=dmperm(G);rep=(1:m).';
for k=1:numel(blocks)-1,ids=p(blocks(k):blocks(k+1)-1);rep(ids)=min(ids);end
[~,~,iv]=unique(rep(iv));
end
function x=edgepts(p,i,t)
a=ones(size(t));switch i,case 1,x=evaluate(p,t,-a);case 2,x=evaluate(p,a,t);case 3,x=evaluate(p,t,a);case 4,x=evaluate(p,-a,t);end
end
