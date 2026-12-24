function [apply,d]=mlfmm3d_wave_operator(X,k,sig,o,inspect)
% Diagonal plane-wave Helmholtz MLFMA. Physical point quadrature, the zero
% diagonal and the EFIE near corrections belong to the calling discretization.
if nargin<5,inspect=false;end
assert(isreal(X)&&size(X,2)==3&&all(isfinite(X(:)))&&k>0&&ismember(sig,[-1 1]));
n=size(X,1);lo=min(X,[],1);hi=max(X,[],1);width=max(hi-lo)*(1+64*eps);
assert(width>0);origin=(lo+hi-width)/2;tol=o.operator_tolerance;assert(tol>0&&tol<1);
h=pick(o,'wave_leaf_lambda',.8);ip=pick(o,'wave_interp',10);pad=pick(o,'wave_extra_order',0);
assert(h>0&&ip>=4&&ip==floor(ip)&&pad>=0&&pad==floor(pad));
depth=min(o.tree_depth,max(0,ceil(log2(width*k/(2*pi*h)))));leaf=depth+1;
assert(depth<=20,'Octree coordinates exceed exact integer key range.');
bits=min(2^depth-1,max(0,floor((X-origin)/(width/2^depth))));
[coord,~,box]=unique(bits,'rows');[~,perm]=sort(box);counts=accumarray(box,1);
z=cell(leaf,1);z{leaf}=struct('coord',coord,'counts',counts);
for l=leaf:-1:2
    c=z{l}.coord;[cp,~,par]=unique(floor(c/2),'rows');z{l}.parent=par;
    z{l}.oct=1+mod(c,2)*[1;2;4];z{l-1}=struct('coord',cp,'counts',accumarray(par,z{l}.counts));
end
if depth>=2,first=3;else,first=leaf+1;end
budget=o.memory_limit_mb*2^20;host=0;peak=0;far=0;equiv=0;interp={};Tleaf={};edNear=[];
parallel_host=~inspect&&leaf>=first&&~strcmp(o.backend,'mcode_serial')&&o.native_threads~=1&& ...
    exist('OCTAVE_VERSION','builtin')~=0&&exist('mom3d_host_oct','file')==3&& ...
    any(strcmp(o.precision,{'fp64_compat','fp64_scaled'}))&&numel(counts)>=32&&n<=intmax('int32');
setup=struct('translation_s',0,'cache_s',0,'leaf_s',0,'upload_s',0);
for l=1:leaf
    a=width/2^(l-1);v=z{l};c=v.coord;nb=size(c,1);v.center=origin+(c+.5)*a;
    if l>=first
        ka=k*sqrt(3)*a;beta=-log10(tol);
        L=max(3,ceil(ka+1.8*beta^(2/3)*ka^(1/3))+pad);
        % At very low frequency h_l grows before the j_l factor cancels it.
        % Do not silently use this high-frequency translation outside its domain.
        assert(ka>=.9,'MoM3D:WaveLowFrequency','Use the interpolatory operator for electrically very small boxes.');
        v.L=L;nd=2*(L+2)^2;
        [v.edges,delta]=pairs(c,2^(l-1),true);
        nt=size(delta,1);nf=size(v.edges,1);far=far+nf;
        equiv=equiv+sum(v.counts(v.edges(:,1)).*v.counts(v.edges(:,2)));
        host=host+16*nd*(nt+8)+24*nf;peak=max(peak,16*nd*nb*4);
        if l==leaf,host=host+16*nd*n;end
        if inspect,z{l}=v;if l==leaf,edNear=pairs(c,2^(l-1),false);end;continue;end
        assert(L+2<=16384&&host+7*peak<.85*budget,'Wave spectra and four-column work vectors exceed host memory budget.');
        [v.dir,wt,v.th]=sphere_rule(L+2);
        wclock=tic;
        if parallel_host&&nt>0
            rho=sqrt(sum(delta.^2,2));kr=(k*a)*rho.';
            b0=1i*exp(-1i*kr)./kr;b1=(1i+1./kr).*b0;ph=-1i;
            coeff=complex(zeros(L+1,nt));coeff(1,:)=b0;coeff(2,:)=-3i*b1;
            for j=2:L
                b2=(2*j-1)./kr.*b1-b0;ph=ph*(-1i);
                coeff(j+1,:)=((2*j+1)*ph)*b2;b0=b1;b1=b2;
            end
            v.trans=mom3d_host_oct('translations',v.dir,delta./rho,coeff,((-1i*k)/(4*pi))*wt,sig,o.native_threads);
        else
        v.trans=complex(zeros(nd,nt));for t=1:nt
            vec=delta(t,:);rho=norm(vec);mu=v.dir*(vec.'/rho);
            p0=ones(nd,1);p1=mu;kr=k*a*rho;b0=1i*exp(-1i*kr)/kr;b1=(1i+1/kr)*b0;
            f=b0*p0-3i*b1*p1;ph=-1i;
            for j=2:L
                p2=((2*j-1)*mu.*p1-(j-1)*p0)/j;b2=(2*j-1)/kr*b1-b0;ph=ph*(-1i);
                f=f+((2*j+1)*ph*b2)*p2;p0=p1;p1=p2;b0=b1;b1=b2;
            end
            f=((-1i*k)/(4*pi))*wt.*f;if sig<0,f=conj(f);end;v.trans(:,t)=f;
        end
        end
        setup.translation_s=setup.translation_s+toc(wclock);
        v.ptr=int32([0;cumsum(accumarray(v.edges(:,1),1,[nb 1]))]);
        v.src=int32(v.edges(:,2)-1);v.tid=int32(v.edges(:,3)-1);
    end
    if l==leaf,edNear=pairs(c,2^(l-1),false);end
    z{l}=v;
end
nearp=sum(counts(edNear(:,1)).*counts(edNear(:,2)));assert(nearp+equiv==double(n)^2,'Wave lists do not partition ordered point pairs.');
if inspect
    apply=[];d=struct('solver','diagonal_plane_wave_mlfma','points',n,'depth',depth,'leaves',numel(counts), ...
        'ordered_direct_point_pairs',nearp,'ordered_far_equivalent_point_pairs',equiv,'near_pairs',size(edNear,1),'far_pairs',far, ...
        'wave_orders',cellfun(@(v)v.L,z(first:end)),'memory_estimate_bytes',host+7*peak,'probed',false);return
end
off=[0;cumsum(counts)];nx=X(perm,:);nearcache=[];nearSerial={};serial=strcmp(o.backend,'mcode_serial');
gpu=strcmp(o.backend,'cuda');ndll='';here=fileparts(mfilename('fullpath'));
wclock=tic;
if ~serial
    if gpu,ndll=fullfile(here,'mlfmm3d_cache_cuda.dll');end
    assert(exist('mlfmm3d_cache_mex','file')==3,'Missing native near backend.');
    [nid,nbytes]=mlfmm3d_cache_mex('create',nx,int32(repelem((0:numel(counts)-1)',counts)),int32(off), ...
        int32([0;cumsum(accumarray(edNear(:,1),1,[numel(counts) 1]))]),int32(edNear(:,2)-1),k,sig,o.native_threads,o.gpu_limit_mb, ...
        min([o.interaction_cache_mb,.12*o.memory_limit_mb,.25*o.gpu_limit_mb]),ndll);
    nearcache=own(nid);
else
    nbytes=0;if nearp*16<min(.12*budget,o.interaction_cache_mb*2^20)
        nearSerial=cell(size(edNear,1),1);for t=1:numel(nearSerial)
            i=edNear(t,1);j=edNear(t,2);nearSerial{t}=mom3d_green(nx(off(i)+1:off(i+1),:),nx(off(j)+1:off(j+1),:),k,sig,o);
        end;nbytes=16*nearp;
    end
end
setup.cache_s=toc(wclock);
for l=first+1:leaf
    g=z{l-1};v=z{l};interp{l}=transfer(v.th,g.th,ip);
    a=width/2^(l-1);oct=dec2bin(0:7,3)-'0';delta=(fliplr(oct)-.5)*a;
    v.shift=exp(1i*sig*k*(g.dir*delta.'));z{l}=v;
end
parallel_leaf=parallel_host;wclock=tic;
if parallel_leaf
    g=z{leaf};Tleaf=mom3d_host_oct('phases',g.dir,nx,g.center,off,sig*k,o.native_threads);
elseif leaf>=first
    g=z{leaf};Tleaf=cell(numel(counts),1);for j=1:numel(counts)
        ii=off(j)+1:off(j+1);Tleaf{j}=exp(1i*sig*k*(g.dir*(nx(ii,:)-g.center(j,:)).'));
    end
end
setup.leaf_s=toc(wclock);
dev=[];angularBytes=0;angularBatch=0;wclock=tic;
if gpu && leaf>=first && pick(o,'wave_device',true)
    assert(exist('mlfmm3d_wave_gpu_mex','file')==3,'Build the CUDA angular backend or explicitly select CPU angular work.');
    packed=cell(leaf-first+1,1);
    for l=first:leaf
        g=z{l};params={numel(g.th),g.ptr,g.src,g.tid,g.trans};
        if l>first
            u=interp{l};nbp=size(z{l-1}.coord,1);kids=-ones(8,nbp,'int32');
            kids(sub2ind([8 nbp],g.oct,g.parent))=int32(0:numel(g.oct)-1);
            params=[params,{int32(g.parent-1),int32(g.oct-1),kids,g.shift,stencil(u.ph),stencil([u.t0.' u.t1.']),stencil(u.ph.'),stencil([u.t0 u.t1])}];
        end;packed{l-first+1}=params;
    end
    available=o.gpu_limit_mb-(nbytes+200*n+16*size(edNear,1))/2^20;
    [id,angularBytes,angularBatch]=mlfmm3d_wave_gpu_mex('create',packed,available,fullfile(here,'mlfmm3d_wave_cuda.dll'));dev=ownwave(id);
    clear packed params
end
setup.upload_s=toc(wclock);
nspec=sum(cellfun(@(v)size(v.dir,1)*size(v.coord,1),z(first:end)));
apply=@execute;d=struct('solver','diagonal_plane_wave_mlfma','parallel_leaf',parallel_leaf,'order',pad,'far_pairs',far,'near_pairs',size(edNear,1),'directional_states',nspec, ...
    'ordered_direct_point_pairs',nearp,'ordered_far_equivalent_point_pairs',equiv,'points',n,'depth',depth,'boxes',sum(cellfun(@(v)size(v.coord,1),z)), ...
    'leaves',numel(counts),'wave_orders',cellfun(@(v)v.L,z(first:end)),'leaf_width_lambda',width*k/(2*pi*2^depth), ...
    'memory_estimate_bytes',host+7*peak,'near_cached_bytes',nbytes,'angular_device_bytes',angularBytes,'angular_device_batch',angularBatch,'angle_interpolation_points',ip,'probe_relative',NaN,'probe_max_over_peak',NaN);
d.setup_seconds=setup;
if isfield(o,'retain_tree')&&o.retain_tree
    nb=cellfun(@(v)size(v.coord,1),z);ends=[0;cumsum(nb)];id=(1:ends(end))';ct=cellfun(@(v)v.center,z,'UniformOutput',false);
    occ=cellfun(@(v)v.counts,z,'UniformOutput',false);lev=repelem((0:depth)',nb);par=zeros(size(lev));oc=par;
    for l=2:leaf,ix=ends(l)+1:ends(l+1);par(ix)=ends(l-1)+z{l}.parent;oc(ix)=z{l}.oct;end
    d.tree=struct('level',lev,'center_xyz_m',vertcat(ct{:}),'half_width_m',width./(2.^(lev+1)),'occupancy',vertcat(occ{:}),'parent_id',par,'octant',oc,'is_leaf',id>ends(leaf));
end
if o.operator_probes>0
    rr=unique(round(linspace(1,n,min(n,o.operator_probes))));v=[exp(1i*(1:n)'*sqrt(2))+.37*exp(-1i*(1:n)'*sqrt(3)),exp(1i*k*((X-mean(X,1))*([1;2;3]/sqrt(14))))];
    yy=execute(v);ref=complex(zeros(numel(rr),2));for j=1:o.block_points:n
        ii=j:min(j+o.block_points-1,n);ref=ref+mom3d_green(X(rr,:),X(ii,:),k,sig,o)*v(ii,:);
    end
    dif=abs(yy(rr,:)-ref);d.probe_relative=max(sqrt(sum(dif.^2))./max(sqrt(sum(abs(ref).^2)),realmin));
    d.probe_xyz_m=X(rr,:);d.probe_error_over_peak=max(dif./max(max(abs(ref)),realmin),[],2);
    [d.probe_max_over_peak,j]=max(d.probe_error_over_peak);d.probe_worst_xyz_m=X(rr(j),:);
    if isfield(d,'tree'),d.probe_leaf_id=ends(leaf)+box(rr);end
    assert(max(d.probe_relative,d.probe_max_over_peak)<=tol,'MoM3D:Compression','Wave probe %.4g / %.4g exceeds %.4g.',d.probe_relative,d.probe_max_over_peak,tol);
end
    function [y,tm]=execute(q)
        watch=tic;tm=zeros(1,5);
        assert(size(q,1)==n&&size(q,2)>=1&&size(q,2)<=4);nc=size(q,2);q=q(perm,:);sm=cell(leaf,1);local=sm;
        if ~isempty(nearcache),y0=mlfmm3d_cache_mex('apply',nearcache.id,full(q));else
            y0=complex(zeros(size(q)));for e=1:size(edNear,1)
                ia=edNear(e,1);ib=edNear(e,2);a0=off(ia)+1:off(ia+1);b0=off(ib)+1:off(ib+1);
                if isempty(nearSerial)
                    for ai=1:o.block_points:numel(a0),ia0=a0(ai:min(ai+o.block_points-1,end));
                        for bj=1:o.block_points:numel(b0),ib0=b0(bj:min(bj+o.block_points-1,end));
                            y0(ia0,:)=y0(ia0,:)+mom3d_green(nx(ia0,:),nx(ib0,:),k,sig,o)*q(ib0,:);
                        end
                    end
                else,y0(a0,:)=y0(a0,:)+nearSerial{e}*q(b0,:);end
            end
        end
        tm(1)=toc(watch);watch=tic;
        if first<=leaf
            if parallel_leaf
                sm{leaf}=mom3d_host_oct('aggregate',Tleaf,off,q,o.native_threads);
            else
                g1=z{leaf};sz=size(g1.dir,1);nbx=numel(counts);S=complex(zeros(sz,nc,nbx));
                for b0=1:nbx,S(:,:,b0)=Tleaf{b0}*q(off(b0)+1:off(b0+1),:);end;sm{leaf}=S;clear S
            end
            tm(2)=toc(watch);watch=tic;
            if ~isempty(dev)
                local{leaf}=mlfmm3d_wave_gpu_mex('apply',dev.id,sm{leaf});sm{leaf}=[];tm(4)=toc(watch);watch=tic;
            else
            for lev=leaf:-1:first+1
                ch=z{lev};pa=z{lev-1};S=complex(zeros(size(pa.dir,1),nc,size(pa.coord,1)));
                for oc=1:8
                    ids=find(ch.oct==oc);if isempty(ids),continue;end;idx=ch.parent(ids);
                    s1=interp_apply(interp{lev},sm{lev}(:,:,ids),false);
                    S(:,:,idx)=S(:,:,idx)+s1.*ch.shift(:,oc);
                end;sm{lev-1}=S;clear S
            end
            tm(3)=toc(watch);watch=tic;
            for lev=first:leaf
                ch=z{lev};ss=sm{lev};nbx=size(ch.coord,1);
                if ~serial&&exist('mlfmm3d_wave_mex','file')==3
                    D=mlfmm3d_wave_mex(ss,ch.trans,ch.ptr,ch.src,ch.tid,o.native_threads);
                else
                    D=complex(zeros(size(ss)));for b0=1:nbx
                        ii=double(ch.ptr(b0))+1:double(ch.ptr(b0+1));if isempty(ii),continue;end
                        v1=ss(:,:,double(ch.src(ii))+1).*reshape(ch.trans(:,double(ch.tid(ii))+1),size(ss,1),1,[]);
                        D(:,:,b0)=sum(v1,3);
                    end
                end
                if lev>first
                    for oc=1:8
                        ids=find(ch.oct==oc);if isempty(ids),continue;end;idx=ch.parent(ids);
                        v1=local{lev-1}(:,:,idx).*conj(ch.shift(:,oc));
                        D(:,:,ids)=D(:,:,ids)+interp_apply(interp{lev},v1,true);
                    end;local{lev-1}=[];
                end;local{lev}=D;sm{lev}=[];clear ss D
            end
            tm(4)=toc(watch);watch=tic;
            end
            if parallel_leaf
                y0=y0+mom3d_host_oct('distribute',Tleaf,off,local{leaf},o.native_threads);
            else
                for b0=1:numel(counts),ii=off(b0)+1:off(b0+1);y0(ii,:)=y0(ii,:)+Tleaf{b0}'*local{leaf}(:,:,b0);end
            end
        end
        y=complex(zeros(size(q)));y(perm,:)=y0;tm(5)=toc(watch);
    end
end
function val=pick(o,k,v)
if isfield(o,k),val=o.(k);else,val=v;end
end
function p=own(id)
p=struct('id',id,'guard',onCleanup(@()mlfmm3d_cache_mex('drop',id)));
end
function p=ownwave(id)
p=struct('id',id,'guard',onCleanup(@()mlfmm3d_wave_gpu_mex('drop',id)));
end
function c=stencil(a)
[i,j,v]=find(a.');c={int32([0;cumsum(accumarray(j,1,[size(a,1) 1]))]),int32(i-1),v};
end
function [edges,delta]=pairs(c,m,far)
% Only neighboring parents export to each other; no dense box-pair matrix.
key=@(x)uint64(1)+uint64(x(:,1))+uint64(m).*(uint64(x(:,2))+uint64(m).*uint64(x(:,3)));
[ks,si]=sort(key(c));maxn=1;if far,maxn=3;end
parts=cell((2*maxn+1)^3,1);delta=zeros(numel(parts),3);j=0;par=floor(c/2);
for x=-maxn:maxn,for y=-maxn:maxn,for z=-maxn:maxn
    dd=[x y z];if far&&max(abs(dd))<=1,continue;end
    h=c-dd;ii=find(all(h>=0 & h<m,2));if isempty(ii),continue;end
    if far,ii=ii(all(abs(par(ii,:)-floor(h(ii,:)/2))<=1,2));end
    [ok,ix]=ismember(key(h(ii,:)),ks);ii=ii(ok);if isempty(ii),continue;end
    j=j+1;delta(j,:)=dd;parts{j}=[ii si(ix(ok)) repmat(j,numel(ii),1)];
end,end,end
delta=delta(1:j,:);if j==0,edges=zeros(0,3);else,edges=sortrows(vertcat(parts{1:j}),[1 2]);end
end
function [s,w,theta]=sphere_rule(n)
% Normalized solid-angle weights sum to one; phi is the contiguous direction.
b=(1:n-1)./sqrt(4*(1:n-1).^2-1);[V,D]=eig(diag(b,1)+diag(b,-1));[x,ix]=sort(diag(D),'descend');theta=acos(x);
phi=(0:2*n-1)'*pi/n;[p,t]=ndgrid(phi,theta);s=[sin(t(:)).*cos(p(:)) sin(t(:)).*sin(p(:)) cos(t(:))];
w=repelem(reshape(V(1,ix).^2,[],1),2*n)/(2*n);
end
function g=transfer(th,TH,p)
% At a pole (negative theta) Fourier azimuth shifts by pi, not a constant
% extrapolation. Split theta interpolation into ordinary and reflected parts.
n=numel(th);N=numel(TH);K=2*n;M=2*N;p=min(p,n);col=[];row=[];val=[];refl=[];
tt=[-flipud(th);th;2*pi-flipud(th)];ids=[(n:-1:1)';(1:n)';(n:-1:1)'];flip=[true(n,1);false(n,1);true(n,1)];
for j=1:N
    c=find(tt<=TH(j),1,'last');ii=max(1,min(3*n-p+1,c-floor((p-1)/2)))+(0:p-1);
    row=[row;repmat(j,p,1)];col=[col;ids(ii)];val=[val;lag(tt(ii),TH(j))];refl=[refl;flip(ii)]; %#ok<AGROW>
end
f=logical(refl);g.t0=sparse(col(~f),row(~f),val(~f),n,N);g.t1=sparse(col(f),row(f),val(f),n,N);
row=zeros(M,p);col=row;val=row;for j=1:M
    pos=(j-1)*K/M;ii=floor(pos)-floor((p-1)/2)+(0:p-1);row(j,:)=j;col(j,:)=mod(ii,K)+1;val(j,:)=lag(ii(:),pos).';
end
g.ph=sparse(row(:),col(:),val(:),M,K);g.d=[K n M N];g.half=[M/2+1:M 1:M/2];
end
function w=lag(x,y)
x=x(:);w=ones(size(x));for k=1:numel(x),ii=[1:k-1 k+1:numel(x)];w(k)=prod((y-x(ii))./(x(k)-x(ii)));end
end
function b=interp_apply(g,a,adj)
K=g.d(1);n=g.d(2);M=g.d(3);N=g.d(4);nc=size(a,2);nb=size(a,3);cols=nc*nb;
if ~adj
    x=reshape(g.ph*reshape(a,K,[]),M,n,cols);v=reshape(permute(x,[1 3 2]),M*cols,n);
    u=reshape(v*g.t0,M,cols,N);q=reshape(v*g.t1,M,cols,N);u=u+q(g.half,:,:);
    b=reshape(permute(u,[1 3 2]),M*N,nc,nb);
else
    u=permute(reshape(a,M,N,cols),[1 3 2]);v=reshape(u,M*cols,N)*g.t0'+reshape(u(g.half,:,:),M*cols,N)*g.t1';
    x=permute(reshape(v,M,cols,n),[1 3 2]);b=reshape(g.ph'*reshape(x,M,[]),K*n,nc,nb);
end
end
