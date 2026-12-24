function g=PanelGrid(s,type,id,q)
%PANELGRID Local SI surface or line samples for one numbered face or gap.
% q = [meridian/length order, azimuth/width order]; never bridges slits.
if isscalar(q),q=[q q];end
assert(numel(q)==2&&all(isfinite(q)&q==fix(q)&q>=2),'Invalid Gauss orders.');
[u,wu]=rule(q(1)); [v,wv]=rule(q(2)); r=s.surface;
o=r.orientation; spin=o.surface_1_normal_sign*(3-2*o.active_surface);
if strcmp(type,'panel')
    p=s.panels(id); g=sector(p.ring,p.segment,'metal'); return
elseif strcmp(type,'monolith')
    a=PanelSet('bounds',r); g=surface_patch(a(1),a(2),0,2*pi,u,wu,v,wv); return
end
h=s.gaps(id); i=h.ring; n=s.segments(i); step=2*pi/n; phi0=h.phi_rad(1);
if strcmp(type,'gap')
    if strcmp(h.kind,'radial')
        j=1+mod(1+h.panel_ids(1)-s.panels(find([s.panels.ring]==i,1)).id,n);
        g=sector(i,j,'slit');
    else
        cuts=ring_cuts(false); chunks=cell(1,numel(cuts)-1);
        for j=1:numel(chunks)
            chunks{j}=surface_patch(h.rho_m(1),h.rho_m(2),cuts(j),cuts(j+1),v,wv,u,wu);
        end
        g=join(chunks);
    end
    return
end
assert(any(strcmp(type,{'line','edge1','edge2'})),'Unknown panel grid type.');
side=strcmp(type,'edge2')-strcmp(type,'edge1');
if strcmp(h.kind,'circular')
    cuts=ring_cuts(true); chunks={}; rc=s.radii_m(i);
    if side~=0,rc=h.rho_m(1+(side>0));end
    for j=1:numel(cuts)-1
        mid=(cuts(j)+cuts(j+1))/2;
        if ~flanked(i,h.rho_m(1),mid)||~flanked(i+1,h.rho_m(2),mid),continue;end
        ph=cuts(j)+(cuts(j+1)-cuts(j))*u;
        a=frame(rc+zeros(size(ph)),ph); a.weight=rc*(cuts(j+1)-cuts(j))*wu;
        a.x=a.er;if side>0,a.x=-a.x;end
        a.t=cross(a.x,a.n,2);chunks{end+1}=a; %#ok<AGROW>
    end
    g=join(chunks);
else
    % The two physical metal lips only begin outside the central junction.
    lo=s.rings(i).metal_start_m;hi=h.rho_m(2); rho=lo+(hi-lo)*u;
    da=asin(min(1,h.width_m./(2*rho))); ph=phi0+side*da;
    a=frame(rho,ph); [~,dz]=RotationalSymmetricEvaluate(r,rho);
    t=a.er.*hypot(1,dz(:))-side*a.ep.*tan(da);
    scale=sqrt(sum(t.^2,2)); t=t./scale;
    a.x=cross(a.n,t,2); orient=sum(a.x.*a.ep,2);
    a.x=a.x.*sign(orient); if side>0,a.x=-a.x;end
    a.t=cross(a.x,a.n,2);a.weight=(hi-lo)*wu.*scale;g=a;
end

    function yes=flanked(ii,rr,ph)
        cnt=s.segments(ii); if cnt==1||s.radial_gap_m==0,yes=true;return;end
        stride=2*pi/cnt; remang=mod(ph-s.offset_deg(ii)*pi/180,stride);
        yes=min(remang,stride-remang)>asin(min(1,s.radial_gap_m/(2*rr)));
    end
    function c=ring_cuts(edges)
        c=[0 2*pi];
        for ii=[i i+1]
            stride=2*pi/s.segments(ii);
            phi=s.offset_deg(ii)*pi/180+(0:s.segments(ii)-1)*stride;
            c=[c mod(phi,2*pi)]; %#ok<AGROW>
            if edges&&s.segments(ii)>1&&s.radial_gap_m>0
                delta=asin(min(1,s.radial_gap_m/(2*h.rho_m(1+(ii>i)))));
                c=[c mod(phi-delta,2*pi) mod(phi+delta,2*pi)]; %#ok<AGROW>
            end
        end
        c=unique(sort(c));
    end
    function z=sector(ii,jj,kind)
        rr=s.rings(ii);step0=2*pi/s.segments(ii);
        base=s.offset_deg(ii)*pi/180+(jj-1)*step0;
        breaks=unique([rr.rho_m(1) rr.metal_start_m rr.rho_m(2)]); chunks={};
        for kk=1:numel(breaks)-1
            a0=breaks(kk); b0=breaks(kk+1); rho=a0+(b0-a0)*u;
            pad=zeros(size(rho));
            if s.segments(ii)>1
                pad=min(step0/2,asin(min(1,s.radial_gap_m./(2*rho))));
            end
            if strcmp(kind,'metal'),l=base+pad;u0=base+step0-pad;else,l=base-pad;u0=base+pad;end
            if b0<=rr.metal_start_m&&strcmp(kind,'metal'),continue;end
            chunks{end+1}=surface_patch(a0,b0,l,u0,u,wu,v,wv); %#ok<AGROW>
        end
        z=join(chunks);
    end
    function a=surface_patch(l,h0,p1,p2,ur,wr,up,wph)
        rho=l+(h0-l)*ur; ph=p1+(p2-p1).*up.';
        if size(ph,1)==1,ph=repmat(ph,numel(ur),1);end
        [~,dz]=RotationalSymmetricEvaluate(r,rho);
        wt=((h0-l)*wr.*rho.*hypot(1,dz(:)).*(p2-p1))*wph.';
        rho=repmat(rho,1,numel(up));a=frame(rho(:),ph(:));a.weight=wt(:);
    end
    function a=frame(rho,ph)
        [z,dz]=RotationalSymmetricEvaluate(r,rho);c=cos(ph);sn=sin(ph); hh=hypot(1,dz);
        a=struct('xyz',[rho.*c rho.*sn z],'n',spin*[-dz.*c -dz.*sn ones(size(z))]./hh, ...
            'er',[c sn dz]./hh,'ep',[-sn c zeros(size(z))],'x',zeros(numel(z),3),'t',zeros(numel(z),3),'weight',zeros(numel(z),1));
    end
    function a=join(c)
        if isempty(c),a=frame(zeros(0,1),zeros(0,1));return;end
        a=c{1}; names=fieldnames(a);
        for f=1:numel(names),parts=cellfun(@(item)item.(names{f}),c,'UniformOutput',false);a.(names{f})=vertcat(parts{:});end
    end
end
function [u,w]=rule(n)
persistent nodes weights
if isempty(nodes),nodes={};weights={};end
if numel(nodes)<n||isempty(nodes{n}),[nodes{n},weights{n}]=GaussLegendreHighOrder(n,0,1);end
u=nodes{n};w=weights{n};
end
