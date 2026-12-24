% Modified for standalone distribution: documentation link updated.
function out=panel_reflector(set,source,directions,frequency_hz,options)
%PANEL_REFLECTOR Complex scattered far field of an aligned polar panel set.
% Local frame throughout. source(xyz) -> struct E,H,ki (unit propagation).
% See ../../API.md: Panels and supports, field conventions and worked calls.
if nargin<5,options=struct();end
folder=fileparts(mfilename('fullpath'));
for f={'panel_po','panel_gap_babinet_po','panel_gap_ptd_johansen','panel_gap_narrow'}
    if exist(fullfile(folder,f{1}),'dir')&&isempty(which(f{1})),addpath(fullfile(folder,f{1}));end
end
if isempty(which('farfield_from_currents')),addpath(fullfile(fileparts(folder),'farfield_from_currents'));end
if isempty(which('PanelSet')),addpath(fullfile(fileparts(fileparts(folder)),'ANTENNA GEOMETRY'));end
s=PanelSet('validate',set);
assert(isscalar(frequency_hz)&&isreal(frequency_hz)&&isfinite(frequency_hz)&&frequency_hz>0);
assert(isa(source,'function_handle'),'Incident E,H and direction provider required.');
d=directions; assert(isreal(d)&&size(d,2)==3&&~isempty(d)&&all(isfinite(d(:)))&&all(sum(d.^2,2)>0));
d=d./sqrt(sum(d.^2,2)); c=299792458; mu=4*pi*1e-7;
p=struct('f',frequency_hz,'k',2*pi*frequency_hz/c,'mu_0',mu,'eta_0_imp',mu*c);
o=struct('mode','auto','output','corrected','baseline','panels','backend','mcode_serial', ...
    'precision','fp64_compat','transport_precision','fp64_compat','precision_bits',256,'order',[8 8 6], ...
    'max_order',[64 64 48],'relative_tolerance',1e-3,'absolute_tolerance',1e-11, ...
    'convergence',true,'include_babinet',true,'include_johansen',true,'include_narrow',true, ...
    'progress',[],'gap_modes',{{}},'source_batch',100000,'axis_audit',true,'component_tolerances',struct(),'projections',struct());
keys=fieldnames(options);
for i=1:numel(keys)
    if ~isfield(o,keys{i}),error('Panel:Option','Unknown option: %s',keys{i});end
    o.(keys{i})=options.(keys{i});
end
assert(any(strcmp(o.backend,{'mcode_serial','native_cpu_parallel','cuda'})),'Unknown execution backend.');
if isfield(options,'transport_precision')
    assert(strcmp(o.precision,o.transport_precision),'The same precision is required for the physical kernel and propagator.');
end
o.transport_precision=o.precision;
precise=~strcmp(o.precision,'fp64_compat');
if precise
    names={'fp64_scaled','double_double','quad_double','mpfr'};bits=[53 106 212 o.precision_bits];
    idx=find(strcmp(o.precision,names));assert(isscalar(idx),'Unknown panel arithmetic precision.');
    assert(~strcmp(o.precision,'mpfr')||strcmp(o.backend,'native_cpu_parallel'),'MPFR requires the CPU MPFR radiation backend.');
    o.precision_bits=bits(idx);assert(o.precision_bits>=53&&o.precision_bits<=4096&&o.precision_bits==fix(o.precision_bits));
    prec=fullfile(folder,'precision');addpath(prec);if exist('OCTAVE_VERSION','builtin'),rt='octave';else,rt='matlab';end
    addpath(fullfile(prec,rt));assert(exist('panel_arithmetic','file')==3,'Build the panel arithmetic extension first (build_panel_arithmetic).');
    if ispc&&strcmp(rt,'matlab')
        bin=fullfile(getenv('ProgramFiles'),'GNU Octave','Octave-10.3.0','mingw64','bin');
        if exist(bin,'dir')&&isempty(strfind(lower(getenv('PATH')),lower(bin))),setenv('PATH',[bin pathsep getenv('PATH')]);end
    end
    addpath(fullfile(fileparts(folder),'field_combine'));
    pc=un(PanelNumber(1,o.precision_bits),'pi');p.k=2*pc*frequency_hz/c;
    p.mu_0=4*pc/10000000;p.eta_0_imp=p.mu_0*c;
else
    o.precision_bits=53;
end
assert(any(strcmp(o.transport_precision,{'fp64_compat','fp64_scaled','double_double','quad_double','mpfr'})));
assert(~strcmp(o.transport_precision,'mpfr')||strcmp(o.backend,'native_cpu_parallel'),'MPFR transport requires native CPU.');
assert(any(strcmp(o.mode,{'auto','narrow','wide'}))&&any(strcmp(o.baseline,{'panels','monolith'})));
assert(any(strcmp(o.output,{'corrected','delta','panel_po','babinet','johansen','narrow','monolith'})));
assert(isscalar(o.relative_tolerance)&&isfinite(o.relative_tolerance)&&o.relative_tolerance>=0&& ...
    isscalar(o.absolute_tolerance)&&isfinite(o.absolute_tolerance)&&o.absolute_tolerance>=0);
assert(isscalar(o.source_batch)&&isfinite(o.source_batch)&&o.source_batch>=1&&o.source_batch==fix(o.source_batch));
for key={'order','max_order'}
    q=o.(key{1});assert(isnumeric(q)&&numel(q)==3&&isreal(q)&&all(isfinite(q)&q==fix(q)&q>=2));o.(key{1})=q(:).';
end
assert(all(o.max_order>=o.order));
for key={'convergence','include_babinet','include_johansen','include_narrow','axis_audit'}
    v=o.(key{1});assert(isscalar(v)&&(islogical(v)||isnumeric(v))&&ismember(v,[0 1]),'Expected a boolean option.');
end
ratio=[s.gaps.projected_m]*frequency_hz/c; mode=cell(size(ratio)); mismatches=[];
assert(isempty(o.gap_modes)||(iscell(o.gap_modes)&&numel(o.gap_modes)==numel(ratio)),'Supply exactly one override per gap ID.');
for i=1:numel(ratio)
    natural='wide';if ratio(i)<.32,natural='narrow';end
    m=o.mode;if ~isempty(o.gap_modes)&&~isempty(o.gap_modes{i}),m=o.gap_modes{i};end
    if strcmp(m,'auto'),m=natural;end
    assert(any(strcmp(m,{'wide','narrow'})),'Invalid per-gap model.');mode{i}=m;
    if ~strcmp(m,natural),mismatches(end+1)=i;end %#ok<AGROW>
end
if ~isempty(mismatches),warning('Panel:RegimeOverride','Forced model outside the 0.32 lambda rule on %d gaps.',numel(mismatches));end
assert(isstruct(o.component_tolerances)&&isscalar(o.component_tolerances));
assert(isstruct(o.projections)&&isscalar(o.projections));
for pol=fieldnames(o.projections).'
    w=o.projections.(pol{1});assert(isnumeric(w)&&isequal(size(w),size(d))&&all(isfinite(w(:)))&&all(abs(sum(abs(w).^2,2)-1)<1e-10),'Expected one normalized polarization analyser per direction.');
end
for key=fieldnames(o.component_tolerances).'
    v=o.component_tolerances.(key{1});assert(ismember(key{1},{'P','M','S_w','S_n','B','J','D','N','E'}));
    assert(isnumeric(v)&&isreal(v)&&numel(v)==2&&all(isfinite(v))&&all(v>=0),'Use [absolute, relative] for each component.');
end
q=o.order;prev=[];streak=0;hist=struct('order',{},'errors',{},'pass',{});audit={};accepted=false;
while true
    if ~isempty(o.progress),o.progress(q);end
    [a,checked]=level(s,source,d,p,o,q,mode);
    err=struct();pass=false;
    if ~isempty(prev)
        [pass,err]=compare(a,prev,checked,o);
    end
    hist(end+1)=struct('order',q,'errors',err,'pass',pass); %#ok<AGROW>
    if pass,streak=streak+1;else,streak=0;end
    active=[true any(ismember(checked,{'P','M','S_n','S_w','B'})) any(strcmp(checked,'J'))];
    if ~o.convergence,break;end
    if streak>=2
        accepted=true;audit={};
        if o.axis_audit
            for ax=find(active)
                qq=q;qq(ax)=max(2,floor(q(ax)/1.5));
                if qq(ax)==q(ax),accepted=false;continue;end
                [other,~]=level(s,source,d,p,o,qq,mode);
                [ok,errs]=compare(a,other,checked,o);
                audit{end+1}=struct('axis',ax,'order',qq,'pass',ok,'errors',errs); %#ok<AGROW>
                accepted=accepted&&ok;
            end
        end
    end
    if accepted||all(q(active)==o.max_order(active)),break;end
    prev=a;q=min(o.max_order,max(q+2,ceil(1.5*q)));
end
out=a;if precise
    for key=fieldnames(a).',v=a.(key{1});if isa(v,'PanelNumber')
            out.([key{1} '_precision_components'])=payload(v);out.(key{1})=double(v);
        end,end
end
out.direction_xyz=d;out.frequency_hz=frequency_hz;out.panel_set_id=s.id;
out.converged=accepted;out.convergence_checked=logical(o.convergence);out.axis_checks=audit;
out.history=hist;out.regime=mode;out.projected_width_wavelengths=ratio;out.forced_gap_ids=mismatches;
out.settings=rmfield(o,'progress');out.units='V (r exp(+ikr) E)';out.checked_components=checked;
end
function [pass,err]=compare(a,b,checked,o)
pass=true;err=struct();
for i=1:numel(checked)
    key=checked{i};av=a.(key);bv=b.(key);dif=abs(av-bv);at=o.absolute_tolerance;rt=o.relative_tolerance;
    if isfield(o.component_tolerances,key),v=o.component_tolerances.(key);at=v(1);rt=v(2);end
    tol=at+rt.*max(abs(av),abs(bv));pass=pass&&all(dif(:)<=tol(:));err.(key)=max(double(dif(:)));
    for pol=fieldnames(o.projections).'
        w=o.projections.(pol{1});pa=sum(av.*w,2);pb=sum(bv.*w,2);
        dp=abs(pa-pb);pass=pass&&all(dp<=at+rt.*max(abs(pa),abs(pb)));
        err.([key '_' pol{1}])=max(double(dp));
    end
end
end

function [a,checked]=level(s,source,d,p,o,q,modes)
sz=size(d);zero=complex(zeros(sz));precise=isa(p.k,'PanelNumber');
if precise,zero=PanelNumber(zero,o.precision_bits);end
keys={'P','M','S_w','S_n','B','J','D','N','E'};
for i=1:numel(keys),a.(keys{i})=zero;end
base=o.baseline;out=o.output;full=any(strcmp(out,{'corrected','delta'}));
needP=strcmp(out,'panel_po')||(strcmp(out,'corrected')&&strcmp(base,'panels'));
needM=strcmp(out,'monolith')||(strcmp(out,'corrected')&&strcmp(base,'monolith'));
wantB=strcmp(out,'babinet')||(full&&o.include_babinet);
wantJ=strcmp(out,'johansen')||(full&&o.include_johansen);
wantN=strcmp(out,'narrow')||(full&&o.include_narrow);
checked={};
if needP,a.P=surface_po(s);checked{end+1}='P';end
if needM
    solid=PanelSet('create',s.surface,[s.id '_solid'],s.radii_m,s.segments,0,0,s.offset_deg);
    a.M=surface_po(solid);checked{end+1}='M';
end
jobs=struct('kind',{},'pos',{},'j',{},'w',{},'n',{});
linejobs={}; point_count=0;line_count=0;hasSw=false;hasSn=false;
for i=1:numel(s.gaps)
    narrow=strcmp(modes{i},'narrow'); h=s.gaps(i);
    % In the monolith/delta path the strip PO terms cancel algebraically.
    % For disabled corrections we still remove the missing metal once.
    needS=(strcmp(out,'narrow')&&narrow)||(strcmp(out,'babinet')&&~narrow)|| ...
        (full&&((strcmp(base,'panels')&&strcmp(out,'corrected'))== ...
        ((narrow&&wantN)||(~narrow&&wantB))));
    if needS||(~narrow&&wantB)
        g=PanelGrid(s,'gap',i,q(1:2));f=incident(g);[js,jb]=panel_gap_babinet_po(g.n,f.E,f.H,p.eta_0_imp);
        if needS
            k='S_w';if narrow,k='S_n';hasSn=true;else,hasSw=true;end; queue(k,g.xyz,js,g.weight,[]);
        end
        if ~narrow&&wantB,queue('B',g.xyz,jb,g.weight,g.n);end
    end
    if narrow&&wantN
        g=PanelGrid(s,'line',i,q(1:2));if isempty(g.weight),continue;end
        f=incident(g);linejobs{end+1}=struct('g',g,'f',f,'w',h.width_m); %#ok<AGROW>
        line_count=line_count+numel(g.weight);
        if line_count>=o.source_batch,flush_lines();end
    elseif ~narrow&&wantJ
        for side={'edge1','edge2'}
            g=PanelGrid(s,side{1},i,q(1:2));if isempty(g.weight),continue;end
            f=incident(g);[x,j,w,n]=panel_gap_ptd_johansen(g,f.E,f.H,f.ki,h.width_m,p.k,p.eta_0_imp,q(3));
            queue('J',x,j,w,n);
        end
    end
end
flush();flush_lines();
if ~isempty(modes)
    if any(strcmp(modes,'wide'))&&wantB,checked{end+1}='B';end
    if any(strcmp(modes,'wide'))&&wantJ,checked{end+1}='J';end
    if any(strcmp(modes,'narrow'))&&wantN,checked{end+1}='D';end
    if hasSw,checked{end+1}='S_w';end
    if hasSn,checked{end+1}='S_n';end
end
a.N=a.S_n+a.D;if hasSn&&wantN,checked{end+1}='N';end
switch out
    case 'panel_po',a.E=a.P;
    case 'monolith',a.E=a.M;
    case 'babinet',a.E=a.S_w+a.B;
    case 'johansen',a.E=a.J;
    case 'narrow',a.E=a.N;
    otherwise
        if strcmp(base,'panels')&&strcmp(out,'corrected')
            a.E=a.P+wantB*a.S_w+wantN*a.S_n;
        else
            a.E=a.M-(~wantB)*a.S_w-(~wantN)*a.S_n;
        end
        a.E=a.E+a.B+a.J+a.D;
end
checked{end+1}='E';
for key={'P','M','S_n','S_w','B','J','D'},if ~any(strcmp(checked,key{1})),a.(key{1})=[];end,end
if ~hasSn||~wantN,a.N=[];end
    function f=incident(g)
        f=source(g.xyz);assert(isstruct(f)&&all(isfield(f,{'E','H','ki'})),'Source must return E,H,ki.');
        for ky={'E','H','ki'}
            v=f.(ky{1});if precise,v=PanelNumber(v,o.precision_bits);f.(ky{1})=v;end
            assert(isequal(size(v),size(g.xyz))&&all(isfinite(v(:))),'Invalid sampled incident vector.');
        end
        assert(all(imag(double(f.ki(:)))==0)&&all(abs(sum(f.ki.^2,2)-1)<1e-7),'Source propagation vectors must be unit vectors.');
        if any(sum(f.ki.*g.n,2)>1e-8),error('Panel:Side','Illumination incident on back of selected panel surface.');end
    end
    function ef=surface_po(set0)
        ef=zero;xx={};jj={};ww={};np=0;
        for u=1:numel(set0.panels)
            grid=PanelGrid(set0,'panel',u,q(1:2)); f0=incident(grid);
            xx{end+1}=grid.xyz;jj{end+1}=panel_po(grid.n,f0.H);ww{end+1}=grid.weight; %#ok<AGROW>
            np=np+numel(grid.weight);
            if np>=o.source_batch||u==numel(set0.panels)
                ef=ef+radiate(vertcat(xx{:}),vertcat(jj{:}),vertcat(ww{:}),d,p,o);
                xx={};jj={};ww={};np=0;
            end
        end
    end
    function queue(kind,x,j,w,n)
        jobs(end+1)=struct('kind',kind,'pos',x,'j',j,'w',w,'n',n);
        point_count=point_count+prod(size(w));if point_count>=o.source_batch,flush();end
    end
    function flush()
        if isempty(jobs),return;end
        for ky=unique({jobs.kind})
            z=jobs(strcmp({jobs.kind},ky{1}));pos=vertcat(z.pos);j0=vertcat(z.j);wt=vertcat(z.w);nn=vertcat(z.n);
            if isempty(nn)
                val=radiate(pos,j0,wt,d,p,o);
            elseif front_hemisphere(nn,d)
                val=cross(d,radiate(pos,j0,wt,d,p,o),2);
            else
                val=zero;
                for v0=1:size(d,1)
                    gamma=2*(nn*d(v0,:).'>=0)-1;
                    val(v0,:)=cross(d(v0,:),radiate(pos,j0.*gamma,wt,d(v0,:),p,o),2);
                end
            end
            a.(ky{1})=a.(ky{1})+val;
        end
        jobs=jobs([]);point_count=0;
    end
    function flush_lines()
        if isempty(linejobs),return;end
        gs=cellfun(@(v)v.g,linejobs,'UniformOutput',false); fs=cellfun(@(v)v.f,linejobs,'UniformOutput',false);
        gg=catstruct(gs);ff=catstruct(fs); widths=cellfun(@(v)v.w*ones(size(v.g.weight)),linejobs,'UniformOutput',false);ww=vertcat(widths{:});
        for u0=1:size(d,1)
            F=panel_gap_narrow(gg,ff.E,ff.H,ff.ki,d(u0,:),ww,p.k,p.eta_0_imp);
            a.D(u0,:)=a.D(u0,:)+radiate(gg.xyz,F/(-1i*p.k*p.eta_0_imp),gg.weight,d(u0,:),p,o);
        end
        linejobs={};line_count=0;
    end
end
function z=catstruct(items)
z=struct();fields=fieldnames(items{1});
for i=1:numel(fields),v=cellfun(@(x)x.(fields{i}),items,'UniformOutput',false);z.(fields{i})=vertcat(v{:});end
end
function E=radiate(pos,j,w,d,p,o)
if isa(p.k,'PanelNumber')
    phys=p;for key={'mu_0','k','eta_0_imp'},phys.(key{1})=payload(p.(key{1}));end
    src=struct('xyz_m',transfer(pos),'J_Apm',transfer(j),'dS_m2',transfer(w));target=struct('direction_xyz',transfer(d));
    ff=farfield_from_currents(src,target,phys,struct('algorithm','direct','output','pattern','precision',o.precision, ...
        'precision_bits',o.precision_bits,'backend',o.backend,'return_precision_components',true));
    E=PanelNumber(ff.E_precision_components,o.precision_bits);return
end
ff=farfield_from_currents(struct('xyz_m',pos,'J_Apm',j,'dS_m2',w),struct('direction_xyz',d),p, ...
    struct('algorithm','direct','output','pattern','precision',o.transport_precision,'precision_bits',o.precision_bits,'backend',o.backend));
E=ff.E_radiation_V;
end
function v=transfer(v),if isa(v,'PanelNumber'),v=payload(v);end,end
function yes=front_hemisphere(n,d)
lo=min(n,[],1);hi=max(n,[],1);v=max(d,0)*lo.'+min(d,0)*hi.';
yes=all(v>=0);if yes,return;end
for j=1:32:size(d,1)
    if any(any(n*d(j:min(j+31,end),:).'<0)),return;end
end
yes=true;
end
