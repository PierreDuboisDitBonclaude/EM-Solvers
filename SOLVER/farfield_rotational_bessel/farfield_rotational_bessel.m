function [field,info]=farfield_rotational_bessel(source,target,phys,options)
%FARFIELD_ROTATIONAL_BESSEL Experimental analytical azimuth integral.
% Complete horizontal rings about global Z only; the two signed m=1
% harmonics must reconstruct the actual cylindrical current on every ring.
% Requires the standard farfield_from_currents precision transport package.
if nargin<4,options=struct();end
clock=tic;
check=strcmp(getopt(options,'operation','field'),'symmetry_check');
if check
    field=struct();
    info=struct('operation','symmetry_check','algorithm','rotational_bessel', ...
        'eligible',false,'required_m',[-1 1],'reason','','symmetry_residual',NaN, ...
        'scope','sampled currents only; repeat after azimuth refinement');
    try
        [~,~,err,~,count,tol]=rings(source,options);
        info.symmetry_residual=err;info.ring_count=numel(count);
        info.symmetry_tolerance=tol;info.eligible=err<=tol;
        if ~info.eligible,info.reason='Cylindrical current contains other harmonics.';end
    catch ex
        if ~strncmp(ex.identifier,'Bessel:',7),rethrow(ex);end
        info.reason=ex.message;
    end
    info.elapsed_seconds=toc(clock);
    return;
end
precision=drd_farfield.core.precision_io('mode',getopt(options,'precision','fp64_compat'));
backend=getopt(options,'backend','mcode_serial');
if any(strcmp(backend,{'native_cpu_parallel','openmp'})),backend='native_cpu';end
if strcmp(backend,'serial_mcode'),backend='mcode_serial';end
assert(~getopt(options,'round_to_fp64',false),'Bessel:Precision','No implicit rounding for rotational radiation.');
assert(strcmp(getopt(options,'algorithm','rotational_bessel'),'rotational_bessel'),'Invalid Bessel algorithm.');
assert(~isfield(options,'backend_function')&&~getopt(options,'calculate_current',false),'Unsupported far-field option.');
assert(any(strcmp(backend,{'mcode_serial','native_cpu','cuda'})),'Bessel:Backend','Unknown Bessel backend.');
bits=0;
switch precision
    case 'fp64_compat'
    case 'fp64_scaled',bits=53;
    case 'double_double',bits=106;
    case 'quad_double',bits=212;
    case 'mpfr',bits=getopt(options,'precision_bits',256);
    otherwise,error('Bessel:Precision','Unsupported precision.');
end
assert(strcmp(precision,'fp64_compat')||(isscalar(bits)&&isfinite(bits)&&bits>=53&&bits<=65536&&bits==fix(bits)), ...
    'Bessel:Precision','Requested precision_bits must be between 53 and 65536.');
assert(~strcmp(precision,'mpfr')||strcmp(backend,'native_cpu'),'Bessel:Precision','MPFR requires native CPU.');
output=getopt(options,'output','pattern');pattern=strcmp(output,'pattern');
assert(pattern||strcmp(output,'at_radius'),'Choose pattern or at_radius.');
[args,conversion]=drd_farfield.core.precision_io('inputs',precision,{source,target,phys},options);
s=args{1};t=args{2};p=args{3};
q=@drd_farfield.core.direct_precision_payload;
items={q('quantity',s,'xyz_m',{'xyz'}),q('quantity',s,'J_Apm',{'J'}), ...
    q('quantity',s,'dS_m2',{'dS'}),q('quantity',t,'direction_xyz',{'direction'}), ...
    q('quantity',p,'k',{}),q('quantity',p,'f',{}),q('quantity',p,'mu_0',{}), ...
    q('quantity',p,'eta_0_imp',{}),q('quantity',t,'observation_radius_m',{'observation_radius'},1)};
for j=[1 3:9]
    assert(~any(items{j}.imag_components(:)),'Bessel:Real','Geometric and physical inputs must be real.');
end
D=real(q('double',items{4}));
scalars=cellfun(@(v)real(q('double',v)),items(5:9));
assert(all(isfinite(scalars)&scalars>0),'Bessel:Constants','Invalid physical parameters or observation radius.');
nt=size(D,1);
assert(nt>0&&isequal(size(D),[nt,3])&&all(isfinite(D(:))),'Invalid observation directions.');
len=hypot(hypot(D(:,1),D(:,2)),D(:,3));
assert(all(len>0&isfinite(len)),'Invalid observation direction.');d=D./len;
% Only the eligibility test uses preview values. Normalize the current per
% ring in exponent space so extremely weak rings cannot disappear here.
[g,C,defect,id,count,tol]=rings(s,options,items);
nr=numel(count);n=numel(id);
assert(defect<=tol,'Bessel:Excitation','Non-dipolar cylindrical current (maximum ring residual %.4g).',defect);
field=struct('direction_xyz',d,'time_convention','exp(+j*omega*t)');
implementation='mcode_fp64';
if ~strcmp(backend,'native_cpu')
    block=getopt(options,'direction_block_size',128);
    assert(isscalar(block)&&isfinite(block)&&block>=1&&block==fix(block),'Invalid direction block size.');
end
if ~bits&&~strcmp(backend,'native_cpu')
    if strcmp(backend,'cuda')
        assert(exist('bessel_cuda_mex','file')==3,'Bessel:Build','Build the rotational CUDA backend first.');
        wire=[g real(C(:,:,1)) imag(C(:,:,1)) real(C(:,:,2)) imag(C(:,:,2))];
        [re,im]=bessel_cuda_mex(wire.',d.',scalars(1),fullfile(fileparts(mfilename('fullpath')),'bessel_cuda.dll'));
        E=complex(re,im).';
        E=-1i*scalars(2)*scalars(3)/2*(E-sum(E.*d,2).*d);
        implementation='cuda_fp64';
    else
        E=integrate(g,C,d,scalars,block);
    end
    assert(all(isfinite(E(:))),'Bessel:Range','Invalid numerical result.');
    if ~pattern,E=E.*(exp(-1i*scalars(1)*scalars(5))/scalars(5));end
    H=cross(d,E,2)./scalars(4);
else
    if strcmp(backend,'native_cpu')
        [r,i,re,ie]=native(items,id,n,nt,nr,bits,pattern,options);
        implementation='openmp_fp64';if bits,implementation='openmp_mpfr';end
    elseif strcmp(backend,'cuda')
        [r,i,re,ie]=cuda_expansion(items,id,count,n,nt,bits/53,pattern);
        implementation='cuda_scaled_expansion';
    else
        parts=bessel_expansion(items,id,nt,bits/53,pattern,block);
        [r,i,re,ie]=parts{:};implementation='mcode_scaled_expansion';
    end
    assert(all(isfinite([r(:);i(:);re(:);ie(:)])),'Bessel:Range','Invalid numerical result.');
    names={'E','H','direction'};vals=cell(1,3);
    for j=1:3
        ix=(j-1)*3*nt+(1:3*nt);
        a=struct('real_components',r(ix,:),'imag_components',i(ix,:),'real_exponent2',re(ix,:), ...
            'imag_exponent2',ie(ix,:),'value_size',[nt 3],'precision',precision,'precision_bits',bits);
        vals{j}=q('double',a);
        if bits,field.([names{j} '_precision_components'])=q('pack',a,[nt 3]);end
        if bits==53&&j<3,field.([names{j} '_mantissa_exponent'])=q('scaled',a);end
    end
    E=vals{1};H=vals{2};field.direction_xyz=real(vals{3});
end
if pattern
    field.E_radiation_V=E;field.H_radiation_A=H;
    field.representation='radiation_pattern';field.reference_origin_xyz_m=[0 0 0];
else
    field.E_Vpm=E;field.H_Apm=H;field.observation_radius_m=scalars(5);
    if bits,field.observation_radius_precision_components=q('pack',items{9},[1 1]);end
    field.representation='asymptotic_field_at_radius';
end
info=struct('algorithm','rotational_bessel','experimental',true,'backend',backend, ...
    'precision',precision,'compute_precision',precision,'output_precision',precision,'precision_io',conversion, ...
    'implementation',implementation,'compute_precision_bits',max(bits,53),'selected_m',[-1 1], ...
    'symmetry_residual',defect,'symmetry_tolerance',tol,'source_point_count',n,'ring_count',nr, ...
    'direction_count',nt,'elapsed_seconds',toc(clock),'precision_propagated',true);
end

function [r,i,re,ie]=native(items,id,n,nt,nr,bits,pattern,options)
workers=getopt(options,'threads',0);
assert(isscalar(workers)&&isfinite(workers)&&workers>=0&&workers<=1024&&workers==fix(workers),'Invalid CPU thread count.');
runtime=fullfile(fileparts(fileparts(mfilename('fullpath'))),'farfield_from_currents','+drd_farfield', ...
    '+backends','+native_cpu','+mpfr','runtime','windows-x64-threadsafe');
wire=cellfun(@(v)full([v.real_components v.imag_components v.real_exponent2 v.imag_exponent2]),items,'UniformOutput',false);
[r,i,re,ie]=bessel_rings_mex(wire,full(id),double([n nt nr bits workers pattern]),runtime);
end

function [r,i,re,ie]=cuda_expansion(items,id,count,n,nt,L,pattern)
assert(exist('bessel_cuda_mex','file')==3,'Bessel:Build','Build the rotational CUDA backend first.');
% Keep each component and exponent. Ring ordering is stable even when
% source points from different rings are interleaved.
[~,order]=sort(id);
wire=zeros(7*n+3*nt+5,4*L);offset=0;
keys={'real_components','imag_components','real_exponent2','imag_exponent2'};
for j=1:9
    a=items{j};[m,w]=size(a.real_components);
    assert(w<=L,'Bessel:Precision','Input exceeds the requested component count.');
    idx=(1:m)';
    if j<=3,idx=order(:)+(0:m/n-1)*n;idx=idx(:);end
    for k=1:4
        u=a.(keys{k});wire(offset+(1:m),(k-1)*L+(1:w))=u(idx,:);
    end
    offset=offset+m;
end
lib=fullfile(fileparts(mfilename('fullpath')),'bessel_cuda.dll');
[r,i,re,ie]=bessel_cuda_mex(wire,full([0;cumsum(count)]),double([n nt numel(count) L pattern]),lib);
end

function [g,C,defect,id,count,tol]=rings(s,options,items)
q=@drd_farfield.core.direct_precision_payload;
if nargin<3
    assert(any(isfield(s,{'xyz_m','xyz','xyz_m_precision_components'}))&& ...
        any(isfield(s,{'J_Apm','J','J_precision_components','J_Apm_precision_components'}))&& ...
        any(isfield(s,{'dS_m2','dS','dS_m2_precision_components'})), ...
        'Bessel:Input','Need xyz_m, J_Apm and dS_m2 for the symmetry check.');
    items={q('quantity',s,'xyz_m',{'xyz'}),q('quantity',s,'J_Apm',{'J'}),q('quantity',s,'dS_m2',{'dS'})};
end
assert(~any(items{1}.imag_components(:))&&~any(items{3}.imag_components(:)),'Bessel:Real','Expected real positions and weights.');
xyz=real(q('double',items{1}));w=real(q('double',items{3}));J=items{2};n=size(xyz,1);
assert(n>0&&isequal(size(xyz),[n,3])&&isequal(J.value_size,[n,3])&& ...
    numel(w)==n&&all(isfinite([xyz(:);w(:)]))&&all(w(:)>0),'Bessel:Input','Invalid ring data.');
assert(isfield(s,'ring_id')&&isnumeric(s.ring_id)&&isreal(s.ring_id)&&numel(s.ring_id)==n,'Bessel:Input','Ring IDs required.');
id=double(s.ring_id(:));
assert(all(id>=1&id<=n&id==fix(id)),'Bessel:Input','Invalid ring IDs.');
count=accumarray(id,1);
assert(all(count>=5),'Bessel:Sampling','Use complete rings with at least five Phi points per ring.');
tol=getopt(options,'symmetry_tolerance',1e-10);
assert(isscalar(tol)&&isfinite(tol)&&tol>0&&tol<=1e-8,'Bessel:Tolerance','Invalid symmetry_tolerance (maximum 1e-8).');
n=numel(id);nr=numel(count);[~,ix]=sort(id);
g=zeros(nr,3);C=complex(zeros(nr,3,2));defect=0;first=1;
% Uniform FP64 rings can be checked in blocks without losing a weak
% ring in the norm of the complete aperture. Keep the limb path below.
if all(count==count(1))&&size(J.real_components,2)==1&&~any(J.real_exponent2(:))&&~any(J.imag_exponent2(:))
    ids=reshape(ix,count(1),[]);stride=max(1,floor(65536/count(1)));
    for lo=1:stride:nr
        cols=lo:min(nr,lo+stride-1);I=ids(:,cols);
        X=reshape(xyz(I,1),size(I));Y=reshape(xyz(I,2),size(I));Z=reshape(xyz(I,3),size(I));
        W=reshape(w(I),size(I));R=hypot(X,Y);angles=sort(atan2(Y,X),1);
        good=all(R>0,1)&max(abs(R-R(1,:)),[],1)<=1e-11*R(1,:) ...
            &max(abs(Z-Z(1,:)),[],1)<=1e-11*max(R(1,:),abs(Z(1,:))) ...
            &max(abs(W-W(1,:)),[],1)<=1e-11*W(1,:) ...
            &max(abs(diff([angles;angles(1,:)+2*pi],1,1)-2*pi/count(1)),[],1)<=1e-10;
        assert(all(good),'Bessel:Geometry','Each ring must be centered, circular, uniform in angle and uniformly weighted.');
        g(cols,:)=[R(1,:);Z(1,:);sum(W,1)].';
        U=reshape(complex(J.real_components(I(:)+(0:2)*n),J.imag_components(I(:)+(0:2)*n)),[size(I) 3]);
        scale=max(max(max(abs(real(U)),abs(imag(U))),[],3),[],1);scale(scale==0)=1;
        U=U./scale;c=X./R;s=Y./R;ph=complex(c,s);
        V=cat(3,c.*U(:,:,1)+s.*U(:,:,2),c.*U(:,:,2)-s.*U(:,:,1),U(:,:,3));
        cm=mean(ph.*V,1);cp=mean(conj(ph).*V,1);
        e=sum(sum(abs(V-conj(ph).*cm-ph.*cp).^2,3),1);
        den=sum(sum(abs(V).^2,3),1);err=sqrt(e./max(realmin,den));
        assert(all(isfinite(err)),'Bessel:Range','Invalid current symmetry residual.');
        defect=max(defect,max(err));
        C(cols,:,1)=reshape(cm.*scale,[],3);C(cols,:,2)=reshape(cp.*scale,[],3);
    end
    return;
end
for j=1:nr
    I=ix(first:first+count(j)-1);first=first+count(j);
    x=xyz(I,1);y=xyz(I,2);z=xyz(I,3);r=hypot(x,y);
    a=atan2(y,x);angles=sort(a);
    assert(all(r>0)&&max(abs(r-r(1)))<=1e-11*r(1)&&max(abs(z-z(1)))<=1e-11*max(r(1),abs(z(1)))&& ...
        max(abs(w(I)-w(I(1))))<=1e-11*w(I(1))&& ...
        max(abs(diff([angles;angles(1)+2*pi])-2*pi/count(j)))<=1e-10, ...
        'Bessel:Geometry','Ring %d is not centered, circular, uniformly sampled and uniformly weighted.',j);
    g(j,:)=[r(1),z(1),sum(w(I))];
    rows=[I;I+n;I+2*n];
    R=J.real_components(rows,:);A=J.imag_components(rows,:);
    er=J.real_exponent2(rows,:);ea=J.imag_exponent2(rows,:);
    [~,u]=log2(abs(R));[~,v]=log2(abs(A));
    shift=max([er(R~=0)+u(R~=0);ea(A~=0)+v(A~=0)]);
    if isempty(shift),continue;end
    X=reshape(complex(sum(pow2(R,er-shift),2),sum(pow2(A,ea-shift),2)),[],3);
    c=x./r;s=y./r;
    cyl=[c.*X(:,1)+s.*X(:,2),c.*X(:,2)-s.*X(:,1),X(:,3)];
    phase=[complex(c,-s),complex(c,s)];
    coeff=phase'*cyl/count(j);
    residual=norm(cyl-phase*coeff,'fro')/max(realmin,norm(cyl,'fro'));
    assert(isfinite(residual),'Bessel:Range','Current symmetry cannot be verified.');
    defect=max(defect,residual);
    C(j,:,:)=permute(complex(pow2(real(coeff),shift),pow2(imag(coeff),shift)),[3 2 1]);
end
end

function E=integrate(g,C,d,p,block)
% Average exp(i*x*cos(phi)) times the three cylindrical basis projections.
% m=+/-1 produces J0, J1 and J2, not the receive channels 0,1,2.
k=p(1);E=complex(zeros(size(d)));
for first=1:block:size(d,1)
    ix=first:min(first+block-1,size(d,1));
    az=atan2(d(ix,2),d(ix,1));c=cos(az);s=sin(az);
    x=k*hypot(d(ix,1),d(ix,2))*g(:,1).';
    W=exp(1i*k*d(ix,3)*g(:,2).').*g(:,3).';
    j0=besselj(0,x);j2=besselj(2,x);
    A=W.*(j0-j2)/2;B=1i*W.*(j0+j2)/2;Z=1i*W.*besselj(1,x);
    for h=1:2
        m=2*h-3;
        X=A*C(:,1,h)-m*B*C(:,2,h);
        Y=m*B*C(:,1,h)+A*C(:,2,h);
        F=[c.*X-s.*Y,s.*X+c.*Y,Z*C(:,3,h)];
        E(ix,:)=E(ix,:)+exp(1i*m*az).*F;
    end
end
E=-1i*p(2)*p(3)/2*(E-sum(E.*d,2).*d);
assert(all(isfinite(E(:))),'Bessel:Range','Out of FP64 range. Choose a scaled or higher precision.');
end

function v=getopt(s,key,d)
v=d;if isfield(s,key),v=s.(key);end
end
