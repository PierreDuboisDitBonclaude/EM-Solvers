function [field,info]=axial_csp_contour(src,t,p,o)
%AXIAL_CSP_CONTOUR Analytic PEC annulus, coaxial Huygens CSP, exp(+jwt).
% The source is an analytic continuation, not a sampled-current fit.
started=tic;
if strcmp(opt(o,'operation','field'),'symmetry_check')
    field=struct();
    info=struct('operation','symmetry_check','algorithm','axial_csp_contour', ...
        'eligible',false,'reason','','required_m',[-1 1], ...
        'scope','analytic source and target domain only; not a convergence test');
    try
        state=drd_green.core.precision_io('scan',{src,t,p});
        assert(~state.has_payload,'Contour:Inputs','Only ordinary real SI inputs are accepted.');
        inputs(src,t,p,false);
        info.eligible=true;
    catch ex
        if ~strncmp(ex.identifier,'Contour:',8),rethrow(ex);end
        info.reason=ex.message;
    end
    info.elapsed_seconds=toc(started);
    return;
end
assert(strcmp(opt(o,'operation','field'),'field')&&~opt(o,'reuse_operator',false) ...
    &&~isfield(o,'m_values')&&~isfield(o,'backend_function')&&~isfield(o,'pairwise_backend_function'), ...
    'Contour:Options','Analytic source only. No sampled operator, mode selection or custom kernel.');
state=drd_green.core.precision_io('scan',{src,t,p});
assert(~state.has_payload,'Contour:Inputs','Provide ordinary real SI inputs; extended input payloads are not accepted.');
backend=opt(o,'backend','mcode_serial');
if any(strcmp(backend,{'openmp','native_cpu_parallel'})),backend='native_cpu';end
if strcmp(backend,'serial_mcode'),backend='mcode_serial';end
assert(any(strcmp(backend,{'native_cpu','mcode_serial','cuda'})),'Contour:Backend','Unknown contour backend.');
prec=drd_green.core.precision_io('mode',opt(o,'precision','fp64_compat'));
switch prec
    case 'fp64_compat',bits=0;
    case 'fp64_scaled',bits=53;
    case 'double_double',bits=106;
    case 'quad_double',bits=212;
    case 'mpfr',bits=opt(o,'precision_bits',256);
    otherwise,error('Contour:Precision','Unsupported precision.');
end
assert(~strcmp(prec,'mpfr')||(strcmp(backend,'native_cpu')&&integer(bits,53,65536)), ...
    'Contour:Precision','MPFR requires native_cpu and 53 to 65536 bits.');
workers=opt(o,'threads',0);nr=opt(o,'radial_order',30);nh=opt(o,'angular_order',8);
tol=opt(o,'refinement_tolerance',1e-7);
assert(integer(nr,8,96)&&integer(nh,3,36)&&integer(workers,0,1024)&& ...
    scalar(tol)&&tol>0&&tol<=1e-3,'Contour:Options','Invalid quadrature, tolerance or thread count.');
want=[flag(o,'calculate_electric',false),flag(o,'calculate_magnetic',true),flag(o,'calculate_current',true)];
assert(any(want)&&(~want(3)||want(2)),'Contour:Outputs','Request E and/or H. Current requires H.');
[a,x,lo,hi,reference]=inputs(src,t,p,want(3));
% The six meridional coefficients depend only on (rho,z). Share exactly
% equal pairs, without rounding radii or transforming extended outputs in FP64.
if bits==0
    [rz,~,index]=unique(x(:,1:2),'rows');
    y=[rz repmat([1 0 0 0 0 1 0 1 0],size(rz,1),1)];
else
    y=x;
end
paths=segments(y(:,1),y(:,2),a,lo,hi);
data=[y paths].';
base=quadsolve(data,a,nr,nh,backend,bits,workers);
[fine,pack]=quadsolve(data,a,nr+8,nh+3,backend,bits,workers);
if ~bits
    base=rotate_field(base(index,:),x);
    fine=rotate_field(fine(index,:),x);
end
diffs=zeros(1,3);
for j=1:3
    I=(j-1)*3+(1:3);
    diffs(j)=max(vecnorm(fine(:,I)-base(:,I),2,2)./max(realmin,vecnorm(fine(:,I),2,2)));
end
assert(all(isfinite(diffs))&&all(diffs(want)<=tol),'Contour:Refinement', ...
    'Contour refinement E/H/J: %.3g / %.3g / %.3g. Refine or check with direct Green.',diffs);
field=struct('xyz_m',t.xyz_m,'E_Vpm',[],'H_Apm',[],'J_Apm',[], ...
    'representation','full_finite_distance_field','illumination_model','none_all_points_evaluated', ...
    'time_convention','exp(+j*omega*t)','phase_reference',reference);
names={'E','H','J'};labels={'E_Vpm','H_Apm','J_Apm'};
q=@drd_green.core.green_precision_payload;n=size(fine,1);
for j=find(want)
    field.(labels{j})=fine(:,(j-1)*3+(1:3));
    if bits
        I=(j-1)*3*n+(1:3*n);
        z=struct('real_components',pack{1}(I,:),'imag_components',pack{2}(I,:), ...
            'real_exponent2',pack{3}(I,:),'imag_exponent2',pack{4}(I,:), ...
            'precision_bits',bits,'precision',prec,'value_size',[n 3]);
        field.([names{j} '_precision_components'])=q('pack',z,[n 3]);
        if bits==53,field.([names{j} '_mantissa_exponent'])=q('scaled',z);end
    end
end
info=struct('algorithm','axial_csp_contour','experimental',true,'backend',backend, ...
    'phase_reference',reference,'time_convention',field.time_convention, ...
    'target_count',size(x,1),'meridian_count',size(y,1), ...
    'precision',prec,'compute_precision',prec,'output_precision',prec,'precision_bits',max(bits,53), ...
    'input_and_path_precision','fp64','selected_m',[-1 1],'quadrature_orders',[nr nh;nr+8 nh+3], ...
    'max_relative_change_E_H_J',diffs,'refinement_tolerance',tol,'elapsed_seconds',toc(started));
if ~bits,info.arithmetic='fp64';
elseif strcmp(backend,'native_cpu'),info.arithmetic='mpfr';
else,info.arithmetic='scaled_expansion';end
end

function out=rotate_field(v,x)
c=x(:,3);s=x(:,4);P=complex(x(:,8),x(:,9));Q=complex(x(:,10),x(:,11));
E=v(:,1:3).*[P Q P];H=v(:,4:6).*[Q P Q];
xyz=@(f)[c.*f(:,1)-s.*f(:,2),s.*f(:,1)+c.*f(:,2),f(:,3)];
h=xyz(H);out=[xyz(E) h 2*cross(x(:,5:7),h,2)];
end

function [a,x,lo,hi,reference]=inputs(s,t,p,current)
% A strict schema prevents accidental reuse of a sampled, tilted or masked source.
assert(isstruct(t)&&isscalar(t)&&isfield(t,'xyz_m')&&isstruct(p)&&isscalar(p)&& ...
    all(isfield(p,{'k','eta_0_imp'})),'Contour:Inputs','Supply target.xyz_m, phys.k and phys.eta_0_imp.');
schema(s,{'profile','radial_bounds_m','feed'});
schema(s.profile,{'radius_of_curvature_m','conic_constant','vertex_z_m'});
fields={'position_xyz_m','rotation_local_to_global','polarization','field_model', ...
    'taper_db','taper_angle_deg','radiated_power_w'};
if isfield(s.feed,'phase_reference'),fields{end+1}='phase_reference';end
schema(s.feed,fields);
reference=opt(s.feed,'phase_reference','standard_180');
if isstring(reference)&&isscalar(reference),reference=char(reference);end
assert(ischar(reference)&&isrow(reference)&&any(strcmp(reference,{'standard_180','drd_legacy'})), ...
    'Contour:Feed','Use feed.phase_reference = standard_180 or drd_legacy.');
f=s.feed;u=s.profile;
assert(isequal(f.rotation_local_to_global,eye(3))&&isequal(size(f.position_xyz_m),[1 3])&& ...
    all(f.position_xyz_m(1:2)==0)&&strcmp(f.field_model,'gaussian_nearfield_heras_csp'), ...
    'Contour:Feed','Only a +Z axial near-field CSP at [0 0 z] is admissible.');
assert(isa(s.radial_bounds_m,'double')&&isreal(s.radial_bounds_m)&&numel(s.radial_bounds_m)==2,'Contour:Rim','Specify two radii.');
assert(scalar(u.conic_constant),'Contour:Domain','Expected a finite conic constant.');
lo=s.radial_bounds_m(1);hi=s.radial_bounds_m(2);
rc=u.radius_of_curvature_m;z0=u.vertex_z_m;g=-1-u.conic_constant;zf=f.position_xyz_m(3);
k=p.k;eta=p.eta_0_imp;
assert(all(cellfun(@scalar,{lo,hi,rc,z0,g,zf,k,eta,f.taper_db,f.taper_angle_deg,f.radiated_power_w})) ...
    &&rc>0&&g>=0&&hi>lo&&lo>0&&zf<z0&&k>0&&eta>0&&f.taper_angle_deg>0 ...
    &&f.taper_angle_deg<90&&f.radiated_power_w>0,'Contour:Domain','Invalid conic, annulus, medium or beam.');
if isfield(p,'f')&&isfield(p,'mu_0')
    assert(scalar(p.f)&&scalar(p.mu_0)&&p.f>0&&p.mu_0>0&&abs(k*eta-2*pi*p.f*p.mu_0)<1e-10*k*eta, ...
        'Contour:Medium','Frequency, wavenumber, impedance and permeability must be consistent.');
end
mu=cos(f.taper_angle_deg*pi/180);
kb=(log((1+mu)/2)-f.taper_db*log(10)/20)/(1-mu);
assert(kb>0&&kb<300,'Contour:Feed','CSP taper outside the supported range.');
% Factor exp(k*b) out of the field and power normalisation together.
[n,w]=gauss(128,false);
amp=2/eta*sqrt(f.radiated_power_w*eta/(pi*sum(w.*(1+n).^2.*exp(2*kb*(n-1)))));
a=[k eta kb/k amp zf z0 rc g];
xyz=t.xyz_m;
assert(isa(xyz,'double')&&isreal(xyz)&&~issparse(xyz)&&ismatrix(xyz)&&~isempty(xyz)&& ...
    size(xyz,2)==3&&all(isfinite(xyz(:))),'Contour:Target','Use finite N-by-3 target coordinates.');
R=hypot(xyz(:,1),xyz(:,2));Z=xyz(:,3);
sep=min([z0-zf;z0-Z]);dz=z0+hi^2/(rc+sqrt(rc^2+g*hi^2))-Z;
assert(sep>(hi-lo)/2&&hi<=rc&&all(R>0)&&all(k*lo*R./hypot(R+hi,dz)>20), ...
    'Contour:Domain','Near-axis, steep or close geometry. Use ordinary Green transfer.');
normals=zeros(size(xyz));
if current
    assert(isfield(t,'normal_xyz'),'Contour:Normals','Supply unit normals for J.');
    normals=t.normal_xyz;
    assert(isa(normals,'double')&&isreal(normals)&&isequal(size(normals),size(xyz))&& ...
        all(abs(vecnorm(normals,2,2)-1)<1e-10),'Contour:Normals','Supply unit normals for J.');
end
c=xyz(:,1)./R;s=xyz(:,2)./R;
switch f.polarization
    case 'linear_x',P=c;Q=s;
    case 'linear_y',P=s;Q=-c;
    case 'rhcp',P=(c-1i*s)/sqrt(2);Q=(s+1i*c)/sqrt(2);
    case 'lhcp',P=(c+1i*s)/sqrt(2);Q=(s-1i*c)/sqrt(2);
    otherwise,error('Contour:Polarization','Use linear_x, linear_y, rhcp or lhcp.');
end
% The analytic path bypasses gaussian_source. Apply the same sign exactly
% once, to the polarization factors used by every precision and backend.
if strcmp(reference,'standard_180'),P=-P;Q=-Q;end
x=[R Z c s normals real(P) imag(P) real(Q) imag(Q)];
end

function paths=segments(R,Z,a,lo,hi)
% Split each distance branch at its unique real stationary point.
% From either endpoint follow the damped ray to the common midpoint,
% truncating after 40 e-folds of the real-source phase.
paths=zeros(numel(R),32);col=0;
for branch=[1 -1]
    l=lo+zeros(size(R));r=hi+zeros(size(R));
    for j=1:54
        m=(l+r)/2;
        q=sqrt(a(7)^2+a(8)*m.^2);z=a(6)+m.^2./(a(7)+q);dz=m./q;
        D=z-a(5);h=z-Z;v=m-branch*R;
        neg=(m+D.*dz)./hypot(m,D)+(v+h.*dz)./hypot(v,h)<0;
        l(neg)=m(neg);r(~neg)=m(~neg);
    end
    cut=(l+r)/2;
    cut(cut-lo<=4*eps(hi))=lo;cut(hi-cut<=4*eps(hi))=hi;
    for sign=[-1 1]
        if sign<0,L=lo+zeros(size(R));U=cut;else,L=cut;U=hi+zeros(size(R));end
        for step=[1 -1]
            if step>0,x=L;else,x=U;end
            d=step-1i*sign;T=(U-L)/2;left=zeros(size(T));right=T;
            for j=1:38
                if j==1,t=T;else,t=(left+right)/2;end
                w=x+d*t;z=a(6)+w.^2./(a(7)+sqrt(a(7)^2+a(8)*w.^2));
                decay=-a(1)*imag(sqrt(w.^2+(z-a(5)).^2)+sqrt((w-branch*R).^2+(z-Z).^2));
                assert(all(isfinite(decay)&decay>=-1e-6),'Contour:Path','Path is not damped. Use ordinary Green transfer.');
                over=decay>40;right(over)=t(over);left(~over)=t(~over);
                if j==1&&~any(over),break;end
            end
            paths(:,col+(1:4))=[x right repmat([sign step],numel(R),1)];col=col+4;
        end
    end
end
end

function [out,pack]=quadsolve(x,a,nr,nh,backend,bits,workers)
[r,w]=gauss(nr,false);[q,v]=gauss(2*nh,true);
rad=[(r+1)/2 w/2].';ang=[q(q>0) v(q>0)].';pack={};
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
if strcmp(backend,'mcode_serial')
    if ~bits,out=integrate(x,a,rad,ang);return;end
    pack=drd_green.core.axial_contour_expansion(x,a,rad,ang,bits/53);
elseif strcmp(backend,'cuda')
    assert(exist('green_contour_cuda_mex','file')==3,'Contour:Build','Build the contour CUDA backend first.');
    lib=fullfile(root,'green_contour_cuda.dll');
    if ~bits
        [re,im]=green_contour_cuda_mex(x,a,rad,ang,lib);
        out=complex(re,im);return
    end
    [pack{1:4}]=green_contour_cuda_mex(x,a,rad,ang,bits/53,lib);
else
    assert(exist('green_contour_mex','file')==3,'Contour:Build','Build the contour CPU backend first.');
    runtime=fullfile(root,'+drd_green','+backends','+native_cpu','+mpfr','runtime','windows-x64-threadsafe');
    [pack{1:4}]=green_contour_mex(x,a,rad,ang,bits,workers,runtime);
end
assert(all(cellfun(@(v)all(isfinite(v(:))),pack)),'Contour:Range','Invalid numerical result.');
out=reshape(complex(sum(pow2(pack{1},pack{3}),2),sum(pow2(pack{2},pack{4}),2)),[],9);
end

function out=integrate(X,a,rad,ang)
% M-file reference. H_phi,H_r,H_z and E_r,E_phi,E_z are cylindrical
% coefficients; the azimuthal factors are restored only at the target.
k=a(1);eta=a(2);b=a(3);amp=a(4);n=size(X,2);out=complex(zeros(n,9));
for i=1:n
    R=X(1,i);Z=X(2,i);h=zeros(1,6);
    for j=0:7
        seg=X(12+4*j:15+4*j,i);if seg(2)==0,continue;end
        s=1-2*(j>=4);direction=seg(4)-1i*seg(3);
        r=seg(1)+direction*seg(2)*rad(1,:);w=seg(4)*direction*seg(2)*rad(2,:);
        root=sqrt(a(7)^2+a(8)*r.^2);z=a(6)+r.^2./(a(7)+root);slope=r./root;
        y=z-a(5)+1i*b;F=sqrt(r.^2+y.^2);u=1./(k*F);
        q1=u.*(1i+u);q2=1-1i*u;A=1-q1+y.*q2./F;
        B=A+(3*q1-1).*r.*(r+slope.*y)./F.^2-slope.*r.*q2./F;
        U=amp*A./F;V=amp*B./F;W=slope.*U;
        dz=Z-z;L=sqrt((r-s*R).^2+dz.^2);
        pref=-w.*r.*exp(-1i*k*(L+F-1i*b))/(4*pi);
        % D = L - i*t^2/k. The exponential exp(-t^2) is in the
        % half-Hermite weights; the two azimuthal halves are equal.
        t=ang(1,:).';e=-1i*t.^2/k;D=L+e;
        delta=-e.*(2*L+e)./(2*r*R);cs=s+delta;ss=-delta.*(2*s+delta);
        jac=s*2*D.*(-2i*t/k)./(R*r.*sqrt(ss));
        fac=pref.*jac.*ang(2,:).'.*(1+1i*k*D)./D.^3;
        A=U+(V-U).*ss;B=V+(U-V).*ss;
        inv=1./(k*D);u=inv.*(1i+inv);
        ee=1i*k*eta*pref.*jac.*ang(2,:).'./D;proj=(R*cs-r).*U+dz.*W;
        T=ee.*(3*u-1)./D.^2;G=ee.*(1-u);pr=proj.*cs+R*V.*ss;
        sum2=@(v)sum(v(:));
        h=h+[sum2(fac.*(dz.*A-(R-r.*cs).*W.*cs)),sum2(fac.*(r.*W.*ss+dz.*B)), ...
            sum2(fac.*(r.*V.*cs-R*B)),sum2(G.*A+T.*pr.*(R-r.*cs)), ...
            -sum2(G.*B-T.*r.*ss.*(proj-R*V.*cs)),sum2(G.*W.*cs+T.*dz.*pr)];
    end
    c=X(3,i);s=X(4,i);P=complex(X(8,i),X(9,i));Q=complex(X(10,i),X(11,i));
    H=[c*Q*h(2)-s*P*h(1),s*Q*h(2)+c*P*h(1),Q*h(3)];
    E=[c*P*h(4)-s*Q*h(5),s*P*h(4)+c*Q*h(5),P*h(6)];
    out(i,:)=[E H 2*cross(X(5:7,i).',H)];
end
end

function [x,w]=gauss(n,hermite)
j=(1:n-1)';
if hermite,b=sqrt(j/2);mu=sqrt(pi);else,b=j./sqrt(4*j.^2-1);mu=2;end
[V,D]=eig(diag(b,1)+diag(b,-1));[x,I]=sort(diag(D));w=mu*V(1,I).'.^2;
end
function schema(s,names)
assert(isstruct(s)&&isscalar(s)&&isempty(setxor(fieldnames(s),names)), ...
    'Contour:Schema','Only the documented axial conic and CSP parameters are admissible.');
end
function b=integer(x,l,h)
b=scalar(x)&&x>=l&&x<=h&&x==fix(x);
end
function b=scalar(x)
b=isa(x,'double')&&isscalar(x)&&isreal(x)&&isfinite(x);
end
function v=flag(s,k,d)
v=opt(s,k,d);assert(isscalar(v)&&(islogical(v)||isnumeric(v))&&any(v==[0 1]),'Contour:Flag','Expected a boolean.');
end
function v=opt(s,k,d)
if isfield(s,k),v=s.(k);else,v=d;end
end
