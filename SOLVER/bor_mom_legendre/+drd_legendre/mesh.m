function g=mesh(members,frame,o)
% Geometry and current order are independent. Shared meridian endpoints carry flux.
p=o.basis_order;v=linspace(-1,1,o.geometry_order+1)';
V=bsxfun(@power,v,0:o.geometry_order);
cr=[];cz=[];dofs=[];owner=[];odd=[];profiles=cell(size(members));ids=cell(size(members));nd=0;
for j=1:numel(members)
 m=members{j};q=m.profile_rho_z_m;opt=o;
 if isfield(m,'options'),for f=fieldnames(m.options).',opt.(f{1})=m.options.(f{1});end,end
 tol=1e-12*max(1,max(abs(q(:))));front_n=0;
 if strcmp(o.surface_kind,'closed')&&norm(q(1,:)-q(end,:))>tol&&~all(q([1 end],1)<=tol)
    front_n=size(q,1);
    if all(q([1 end],1)>tol)
       if all(diff(q(:,1))<0),q=flipud(q);end;second=q(2,:);
       tmp=rmfield(opt,'meridian_segment_count');q=drd_boc_closed.annular_profile(q,tmp);
       if norm(q(2,:)-second)>tol,q=flipud(q);end
    else
       if q(end,1)<=tol,q=flipud(q);end
       q=drd_boc_closed_geometry.close_disk(q,opt);
    end
 end
 q(:,2)=m.axis_sign*q(:,2)+m.shift;
 dl=diff(q);len=hypot(dl(:,1),dl(:,2));assert(all(len>tol),'Zero-length meridian interval.');
 u=dl./len;turn=sum(u(1:end-1,:).*u(2:end,:),2);
 n=opt.meridian_segment_count;cut=[1;find(turn<cos(pi/6))+1;size(q,1)];
 if front_n>0
    % Thin shells share front/back parameter values. Staggered elements can
    % cross the opposite face even if the original offset is perfectly regular.
    h=front_n;fc=[1;find(turn(1:h-2)<cos(pi/6))+1;h];
    cut=[fc;2*h+1-flipud(fc)];bore=size(q,1)==2*h+1;
    if bore,cut(end+1)=2*h+1;end
    len(h+1:2*h-1)=flipud(len(1:h-1));sf=[0;cumsum(len(1:h-1))];
    half=floor((n-1-bore)/2);face=distribute(half,diff(sf(fc)));
    ct=[face;n-2*half-bore;flipud(face)];if bore,ct(end+1)=1;end
 else
    ss=[0;cumsum(len)];ct=distribute(n,diff(ss(cut)));
 end
 if isfield(m,'piece_elements')
    ct=m.piece_elements(:);assert(front_n==0&&numel(ct)==numel(cut)-1&&all(ct>=1&ct==fix(ct))&&sum(ct)==n,'Invalid counts per smooth meridian piece.');
 end
 if strcmp(o.surface_kind,'closed')
    qq=[q;q(1,:)];area2=sum(qq(1:end-1,1).*diff(qq(:,2))-qq(1:end-1,2).*diff(qq(:,1)));
    if area2>0,q=flipud(q);cut=size(q,1)+1-flipud(cut);len=flipud(len);ct=flipud(ct);end
 end
 s=[0;cumsum(len)];
 rc=zeros(n,size(V,1));zc=rc;ii=0;profile=[];
 for k=1:numel(ct)
   ix=cut(k):cut(k+1);ss=s(ix);ed=linspace(ss(1),ss(end),ct(k)+1);
   t=(v+1)/2*diff(ed)+ones(size(v))*ed(1:end-1);t(1,:)=ed(1:end-1);t(end,:)=ed(2:end);
   r=reshape(interp1(ss,q(ix,1),t(:),'pchip'),size(t));
   z=reshape(interp1(ss,q(ix,2),t(:),'pchip'),size(t));
   rows=ii+(1:ct(k));rc(rows,:)=(V\r).';zc(rows,:)=(V\z).';
   xyz=[r(1,1),z(1,1);reshape(r(2:end,:),[],1),reshape(z(2:end,:),[],1)];
   if ~isempty(profile),xyz=xyz(2:end,:);end;profile=[profile;xyz];ii=ii+ct(k);
 end
 profiles{j}=profile;ids{j}=m.id;periodic=norm(q(1,:)-q(end,:))<=tol;
 ends=zeros(n+1,1);ends(2:n)=nd+(1:n-1);nd=nd+n-1;
 if periodic,nd=nd+1;ends([1 end])=nd;end
 dm=[ends(1:n),ends(2:n+1),zeros(n,2*p-1)];
 for k=1:n
    dm(k,3:end)=nd+(1:2*p-1);nd=nd+2*p-1;odd=[odd dm(k,p+2:end)];
 end
 cr=[cr;rc];cz=[cz;zc];dofs=[dofs;dm];owner=[owner;repmat(j,n,1)];
end
drd_boc_open_geometry.check_clearance(profiles,o.surface_kind);
g=struct('kind','bor_mom_legendre_mesh','frame',frame,'rho_coeff',cr,'z_coeff',cz, ...
 'dofs',dofs,'ndof',nd,'phi_dofs',odd,'member_index',owner,'member_ids',{ids}, ...
 'profiles',{profiles},'basis_order',p,'geometry_order',o.geometry_order,'surface_kind',o.surface_kind);
end
function ct=distribute(n,len)
assert(isscalar(n)&&isfinite(n)&&n==round(n)&&n>=numel(len),'Need at least one element per smooth piece on each face.');
x=(n-numel(len))*len/sum(len);ct=1+floor(x);[~,ix]=sort(x-floor(x),'descend');
ct(ix(1:n-sum(ct)))=ct(ix(1:n-sum(ct)))+1;
end
