function out=pec_struts(s,illum,d,f,opt)
% Finite PEC circular members. Local set frame. Returns scattered field only.
if nargin<5,opt=struct();end
folder=fileparts(mfilename('fullpath'));sol=fileparts(folder);
addpath(fullfile(fileparts(sol),'ANTENNA GEOMETRY'),fullfile(sol,'farfield_from_currents'),fullfile(folder,'canonical_cylinder'),fullfile(folder,'bor_mom_rwg'),fullfile(folder,'bor_mom_legendre'));
s=StrutSet('validate',s);n=numel(s.radius_m);
o=struct('method','canonical_cylinder','backend','mcode_serial','precision','fp64_compat','precision_bits',256, ...
    'axial_points',32,'phi_points',24,'series_order',8,'max_orders',[256 96 24],'end_caps',false,'cap_segments',2, ...
    'convergence',true,'relative_tolerance',1e-3,'absolute_tolerance',1e-10,'bor_options',struct(),'members',1:n,'member_grid',[]);
for key=fieldnames(opt)',k=key{1};assert(isfield(o,k),'Unknown strut setting: %s',k);o.(k)=opt.(k);end
assert(any(strcmp(o.method,{'canonical_cylinder','bor_mom_rwg','bor_mom_legendre'}))&&any(strcmp(o.backend,{'mcode_serial','native_cpu_parallel','cuda'})));
assert(any(strcmp(o.precision,{'fp64_compat','fp64_scaled','double_double','quad_double','mpfr'})));
assert(~strcmp(o.precision,'mpfr')||strcmp(o.backend,'native_cpu_parallel'),'MPFR uses the native CPU backend.');
assert(~isempty(o.members)&&all(ismember(o.members,1:n))&&numel(unique(o.members))==numel(o.members));
mg=o.member_grid;if ~isempty(mg)
    assert(~o.convergence&&strcmp(o.method,'canonical_cylinder')&&size(mg,2)==3&&all(isfinite(mg(:)))&&all(mg(:)==fix(mg(:)))&& ...
        numel(unique(mg(:,1)))==size(mg,1)&&all(ismember(mg(:,1),o.members))&&all(mg(:,2)>=2)&&all(mg(:,3)>=6),'Fixed canonical member grid: unique rows [member_id, axial, phi].');
end
if strcmp(illum.kind,'regular_swe')
    ctr=reshape(illum.options.expansion.center_xyz_m,1,3);rad=illum.certified_radius_m;
    assert(isscalar(rad)&&isfinite(rad)&&rad>0&&all(sqrt(sum((illum.source.xyz_m-ctr).^2,2))>=rad),'The certified interior sphere must contain no source.');
    for i=reshape(o.members,1,[])
        v=s.end_m(i,:)-s.start_m(i,:);u=v/norm(v);a=s.start_m(i,:)-ctr;h=a*u.';
        assert(hypot(max(abs([h h+norm(v)])),norm(a-h*u)+s.radius_m(i))<rad,'Complete cylinder, including both rims, must fit in the source-free sphere.');
    end
elseif strcmp(illum.kind,'outgoing_swe')
    m=illum.source;c=reshape(m.center_xyz_m,1,3);r=illum.source_radius_m;
    assert(isfinite(r)&&isscalar(r)&&r>=m.minimum_valid_radius_m&&norm(reshape(illum.center_m,1,3)-c)<=1e-12*max(1,norm(c)), ...
        'Use the actual outgoing SWE center and at least its full validity radius.');
    for i=reshape(o.members,1,[])
        v=s.end_m(i,:)-s.start_m(i,:);L=norm(v);u=v/L;z=c-s.start_m(i,:);h=z*u.';
        dist=hypot(max([0,-h,h-L]),max(0,norm(z-h*u)-s.radius_m(i)));
        assert(dist>r,'Complete cylinder must lie outside the outgoing SWE source sphere.');
    end
end
assert(isnumeric(d)&&isreal(d)&&size(d,2)==3&&~isempty(d)&&all(isfinite(d(:)))&&all(abs(sum(d.^2,2)-1)<1e-9),'Unit observation vectors required.');
validateattributes(f,{'numeric'},{'scalar','real','finite','positive'});c=299792458;
mu=4*pi*1e-7;p=struct('f',f,'k',2*pi*f/c,'c',c,'mu_0',mu,'epsilon_0',1/(mu*c^2),'eps_0',1/(mu*c^2),'eta_0_imp',mu*c,'eta_0_admit',1/(mu*c),'lambda',c/f);
q=[o.axial_points o.phi_points o.series_order];mx=o.max_orders;
p.strut_backend=o.backend;
bits=53;extended=strcmp(o.method,'canonical_cylinder')&&~strcmp(o.precision,'fp64_compat');
if extended
    names={'fp64_scaled','double_double','quad_double','mpfr'};b=[53 106 212 o.precision_bits];bits=b(strcmp(o.precision,names));
    assert(bits==fix(bits)&&bits>=53&&bits<=4096);
    rt='matlab';if exist('OCTAVE_VERSION','builtin'),rt='octave';end
    lib=fullfile(sol,'panel_reflector','precision');addpath(lib,fullfile(lib,rt),fullfile(sol,'field_combine'),fullfile(folder,'precision',rt));
    if ispc&&strcmp(rt,'matlab')
        bin=fullfile(getenv('ProgramFiles'),'GNU Octave','Octave-10.3.0','mingw64','bin');
        if isempty(strfind(lower(getenv('PATH')),lower(bin))),setenv('PATH',[bin pathsep getenv('PATH')]);end
    end
    assert(exist('strut_hankel','file')==3&&exist('panel_arithmetic','file')==3,'Build the strut and arithmetic precision extensions.');
end
assert(isequal(size(mx),[1 3])&&all(isfinite([q mx]))&&all([q mx]==fix([q mx]))&&all(q>=[2 6 1])&&(~o.convergence||all(mx>=q)));
assert(all(isfinite([o.relative_tolerance o.absolute_tolerance]))&&o.relative_tolerance>=0&&o.absolute_tolerance>=0);
assert(~o.end_caps||~strcmp(o.method,'canonical_cylinder'),'End caps require a finite BOR model.');
if ~strcmp(o.method,'canonical_cylinder')
    assert(q(2)>=8&&mod(q(2),2)==0&&q(2)>2*q(3),'BOR requires an even phi count >=8 and >2m.');
    assert(~o.convergence||(mod(mx(2),2)==0&&mx(2)>2*mx(3)),'BOR refinement requires an even maximum phi count >2m.');
    assert(strcmp(o.precision,'fp64_compat')||(strcmp(o.precision,'fp64_scaled')&&strcmp(o.backend,'mcode_serial'))|| ...
        (any(strcmp(o.precision,{'double_double','quad_double','mpfr'}))&&strcmp(o.backend,'native_cpu_parallel')),'Unsupported BOR precision/backend combination.');
end
hist=[];prev=[];streak=0;ok=false;settings=o;
while true
    o.axial_points=q(1);o.phi_points=q(2);o.series_order=q(3);parts=cell(1,numel(o.members));sources=parts;detail=parts;
    for j=1:numel(o.members)
        i=o.members(j);A=s.start_m(i,:);B=s.end_m(i,:);a=s.radius_m(i);
        o.axial_points=q(1);o.phi_points=q(2);
        if ~isempty(mg),row=find(mg(:,1)==i,1);if ~isempty(row),o.axial_points=mg(row,2);o.phi_points=mg(row,3);end,end
        if strcmp(o.method,'canonical_cylinder')
            sources{j}=strut_canonical(A,B,a,illum,p,o);
            src=sources{j};phys=p;
            if extended
                src.J_Apm=src.J_Apm_precision_components;pp=un(PanelNumber(1,bits),'pi');
                phys.k=payload(2*pp*f/c);phys.mu_0=payload(4*pp/10000000);phys.eta_0_imp=payload(4*pp*c/10000000);
            end
            ff=farfield_from_currents(src,struct('direction_xyz',d),phys,struct('backend',o.backend,'precision',o.precision, ...
                'precision_bits',o.precision_bits,'algorithm','direct','output','pattern','return_precision_components',~strcmp(o.precision,'fp64_compat')));
            parts{j}=ff.E_radiation_V;
            if ~strcmp(o.precision,'fp64_compat')&&isfield(ff,'E_precision_components'),detail{j}=ff.E_precision_components;end
        elseif strcmp(o.method,'bor_mom_legendre')
            [parts{j},sources{j},detail{j}]=strut_bor_mom_legendre(A,B,a,illum,p,d,o);
        else
            [parts{j},sources{j},detail{j}]=strut_bor_mom_rwg(A,B,a,illum,p,d,o);
        end
    end
    if extended
        esum=PanelNumber(detail{1},bits);for j=2:numel(detail),esum=esum+PanelNumber(detail{j},bits);end
        E=double(esum);
    else,E=sum(cat(3,parts{:}),3);end
    assert(all(isfinite(E(:))));
    err=NaN;if ~isempty(prev)
        er=abs(E-prev);err=max(er(:));pass=all(er(:)<=o.absolute_tolerance+o.relative_tolerance*max(abs(E(:)),abs(prev(:))));
        if pass,streak=streak+1;else,streak=0;end
    end
    hist(end+1,:)=[q err];ok=streak>=2; %#ok<AGROW>
    if ~o.convergence||ok||all(q==mx),break;end
    prev=E;q=min(mx,max(q+1,ceil(q*1.5)));
    if ~strcmp(o.method,'canonical_cylinder'),q(2)=min(mx(2),2*ceil(q(2)/2));q(3)=min(q(3),floor((q(2)-1)/2));assert(any(q~=hist(end,1:3)),'Incompatible BOR refinement limits.');end
end
name='Finite PEC mantle, canonical infinite-cylinder series';scope='FP64 geometry and source data; selected precision in Hankel coefficients, current sum, radiation and member sum';
if strcmp(o.method,'bor_mom_rwg'),name='Finite PEC cylinder, BOR-MoM RWG (Rao-Wilton-Glisson)';scope='FP64 assembly and output, selected precision in modal linear solve';end
if strcmp(o.method,'bor_mom_legendre'),name='Finite PEC cylinder, BOR-MoM Fourier / hierarchical Legendre';scope='FP64 ring quadrature and field, selected precision in modal linear solve';end
out=struct('E',E,'member_fields',{parts},'currents',{sources},'detail',{detail},'direction_xyz',d,'frequency_hz',f, ...
    'units','r exp(+ikr) E in V','method',name,'precision_scope',scope,'settings',settings,'orders',q,'history',hist, ...
    'convergence_checked',logical(o.convergence),'converged',ok,'coupling','independently illuminated members; coherent scattered sum');
if extended,out.E_precision_components=payload(esum);end
end
