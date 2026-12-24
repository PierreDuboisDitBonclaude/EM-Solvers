function out=PanelSet(action,varargin)
%PANELSET Independent snapshot of a circular reflector split into polar panels (SI).
switch lower(action)
    case 'create', out=create(varargin{:});
    case 'validate'
        s=varargin{1};
        assert(isstruct(s)&&isscalar(s)&&strcmp(s.kind,'polar_panel_set'),'Expected a polar panel set.');
        out=create(s.surface,s.id,s.radii_m,s.segments,s.circular_gap_m,s.radial_gap_m,s.offset_deg);
        assert(strcmp(s.coordinate_system_id,out.coordinate_system_id),'Panel frame does not match the surface snapshot.');
    case 'equal', out=equal_radii(varargin{:});
    case 'bounds', [a,b]=bounds(varargin{1}); out=[a b];
    case 'arc', out=arc(varargin{:});
    case 'edge', out=edge(varargin{:});
    otherwise, error('PanelSet:Action','Unknown action: %s',action);
end
function v=edge(s,id,which,u)
p=s.panels(id);assert(p.id==id&&isreal(u)&&all(isfinite(u(:))&u(:)>=0&u(:)<=1));
u=u(:);labels={'inner','outer','left','right'};i=find(strcmp(which,labels));assert(isscalar(i),'Unknown panel edge.');
lo=p.rho_m(1);hi=p.rho_m(2);h=0;if s.segments(p.ring)>1,h=s.radial_gap_m/2;end
if i<3,r=lo+zeros(size(u));if i==2,r(:)=hi;end;else,r=lo+(hi-lo)*u;end
a=zeros(size(u));if h>0,a=asin(min(1,h./max(r,realmin)));end
b=p.phi_nominal_rad;
if i<3,ph=b(1)+a+u.*(b(2)-b(1)-2*a);elseif i==3,ph=b(1)+a;else,ph=b(2)-a;end
[z,dz]=RotationalSymmetricEvaluate(s.surface,r);c=cos(ph);sn=sin(ph);ori=s.surface.orientation;
spin=ori.surface_1_normal_sign*(3-2*ori.active_surface);
v=struct('panel_id',id,'edge',which,'gap_id',p.gap_ids(i),'coordinate_system_id',s.coordinate_system_id, ...
    'xyz_m',[r.*c r.*sn z],'normal_xyz',spin*[-dz.*c -dz.*sn ones(size(r))]./hypot(1,dz));
end
end

function [a,b]=bounds(r)
assert(strcmp(r.rim.outer.kind,'circle')&&all(r.rim.outer.center_xy_m==0), ...
    'Polar panel sets require a centred circular outer rim.');
b=r.rim.outer.semi_axes_m(1); a=0;
if strcmp(r.rim.inner.kind,'circle')
    assert(all(r.rim.inner.center_xy_m==0),'Polar panel sets require a centred inner hole.');a=r.rim.inner.radius_m;
elseif ~strcmp(r.rim.inner.kind,'none'),error('PanelSet:Rim','Unsupported inner rim for a polar panel set.');end
end

function s=create(surface,id,radii,counts,wc,wr,offset)
r=RotationalSymmetric(surface); [a,b]=bounds(r);
radii=radii(:).'; counts=counts(:).'; nr=numel(counts);
if nargin<7||isempty(offset),offset=zeros(1,nr);end
offset=offset(:).';
assert(ischar(id)&&~isempty(strtrim(id))&&~strcmp(id,r.id),'Panel set needs its own identifier.');
assert(nr>=1&&nr==numel(radii)&&nr==numel(offset)&&isreal([radii counts offset])&&all(isfinite([radii counts offset])), ...
    'Each ring needs a finite outer radius, segment count and rotation.');
assert(all(counts>=1&counts==fix(counts)),'Segment counts must be positive integers.');
assert(isscalar(wc)&&isscalar(wr)&&isreal([wc wr])&&all(isfinite([wc wr]))&&min(wc,wr)>=0,'Gap widths must be non-negative.');
assert(all(diff([a radii])>0)&&abs(radii(end)-b)<=32*eps(b),'Ring radii must increase up to the exact outer rim.');
radii(end)=b; border=[a radii]; pitch=2*pi./counts;
wp=zeros(1,nr+1);
if nr>1
    [~,dz]=RotationalSymmetricEvaluate(r,radii(1:end-1)); wp(2:nr)=wc./hypot(1,dz);
end
lo=border(1:end-1)+wp(1:end-1)/2; hi=radii-wp(2:end)/2;
assert(all(hi>lo),'Circular gaps overlap or cross a reflector rim.');
s=struct('kind','polar_panel_set','id',id,'name',[r.name ' (panels)'],'coordinate_system_id',r.coordinate_system_id, ...
    'surface',r,'radii_m',radii,'segments',counts,'offset_deg',offset,'circular_gap_m',wc,'radial_gap_m',wr);
p0=[0 cumsum(counts)]; radial_count=counts.*(counts>1 & wr>0);
nc=(nr-1)*(wc>0); g0=nc+[0 cumsum(radial_count)];
panels=struct('id',{},'ring',{},'segment',{},'rho_m',{},'phi_nominal_rad',{},'gap_ids',{});
gaps=struct('id',{},'kind',{},'ring',{},'phi_rad',{},'rho_m',{},'width_m',{},'projected_m',{},'panel_ids',{});
for i=1:nc
    gaps(i)=struct('id',i,'kind','circular','ring',i,'phi_rad',[0 2*pi],'rho_m',[hi(i) lo(i+1)], ...
        'width_m',wc,'projected_m',wp(i+1),'panel_ids',p0(i)+1:p0(i+2));
end
rings=struct('rho_m',{},'metal_start_m',{},'meridian_m',{},'inner_phi_m',{},'outer_phi_m',{});
for i=1:nr
    n=counts(i); d=pitch(i); half=0;
    if radial_count(i)>0,half=wr/2; end
    % Parallel projected radial edges meet at a finite radius for a split centre.
    start=max(lo(i),half/sin(min(pi/2,d/2))); assert(start<hi(i),'Radial gaps consume an entire panel.');
    rings(i)=struct('rho_m',[lo(i) hi(i)],'metal_start_m',start,'meridian_m',arc(r,start,hi(i)), ...
        'inner_phi_m',metal_arc(start,half,d),'outer_phi_m',metal_arc(hi(i),half,d));
    for j=1:n
        p=p0(i)+j; phi=offset(i)*pi/180+(j-1)*d; left=0; right=0;
        if radial_count(i)>0
            left=g0(i)+j; right=g0(i)+1+mod(j,n);
            gaps(left)=struct('id',left,'kind','radial','ring',i,'phi_rad',[phi phi],'rho_m',[lo(i) hi(i)], ...
                'width_m',wr,'projected_m',wr,'panel_ids',[p0(i)+1+mod(j-2,n) p]);
        end
        inner=0; outer=0;
        if wc>0&&i>1,inner=i-1;end
        if wc>0&&i<nr,outer=i;end
        panels(p)=struct('id',p,'ring',i,'segment',j,'rho_m',[start hi(i)], ...
            'phi_nominal_rad',[phi phi+d],'gap_ids',[inner outer left right]);
    end
end
s.rings=rings; s.panels=panels; s.gaps=gaps;
end
function v=metal_arc(r,h,d)
if r==0,v=0;else,v=max(0,r*(d-2*asin(min(1,h/r))));end
end
function s=arc(r,a,b)
if a==b,s=0;return;end
[x,w]=GaussLegendreHighOrder(24,a,b); [~,dz]=RotationalSymmetricEvaluate(r,x);
s=sum(w.*hypot(1,dz(:)));
end
function v=equal_radii(r,n,mode,wc,wr,counts)
if nargin<4,wc=0;end
assert(isscalar(n)&&isfinite(n)&&n==fix(n)&&n>=1&&isscalar(wc)&&isfinite(wc)&&wc>=0);
if nargin<5,wr=0;end
if nargin<6,counts=ones(1,n);end
counts=counts(:).';assert(numel(counts)==n&&all(isfinite(counts)&counts>=1&counts==fix(counts))&&isscalar(wr)&&isfinite(wr)&&wr>=0);
[a,b]=bounds(r); v=linspace(a,b,n+1);v=v(2:end);
if strcmp(mode,'xy'),return;end
assert(strcmp(mode,'meridian'),'Unknown ring spacing.');
total=arc(r,a,b); if n==1,return;end
% The projected gap is centred in rho, not exactly in meridian arclength.
for pass=1:12
    c=v(1:end-1); [~,dz]=RotationalSymmetricEvaluate(r,c); h=wc./(2*hypot(1,dz));
    assert(all(c-h>=a & c+h<=b),'Circular gap crosses the usable aperture.');
    left=arrayfun(@(x,d)arc(r,x-d,x),c,h); right=arrayfun(@(x,d)arc(r,x,x+d),c,h);
    gap=left+right;lo=[a c+h];start=lo;split=counts>1;
    start(split)=max(lo(split),wr./(2*sin(pi./counts(split))));
    assert(all(start<b),'Radial gaps consume an entire ring.');
    trim=arrayfun(@(x,y)arc(r,x,y),lo,start);available=total-sum(gap)-sum(trim);
    assert(available>0,'Gaps occupy the entire meridian.');
    targets=(1:n-1)*available/n+[0 cumsum(gap(1:end-1))]+left+cumsum(trim(1:end-1));
    for i=1:n-1
        v(i)=fzero(@(x)arc(r,a,x)-targets(i),[a b]);
    end
    if max(abs(c-v(1:end-1)))<=32*eps(b),return;end
end
error('PanelSet:Spacing','Equal metal meridian spacing did not converge.');
end
