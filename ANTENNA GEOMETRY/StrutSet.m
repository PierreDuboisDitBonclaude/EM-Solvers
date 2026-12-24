function s=StrutSet(action,varargin)
% All coordinates belong to the named reflector frame, lengths in metres.
switch lower(action)
case 'manual'
    [id,frame,A,B,r]=deal(varargin{:});n=size(A,1);
    if isscalar(r),r=repmat(r,n,1);end
    s=struct('kind','pec_strut_set','name',[id ' (struts)'],'id',id,'coordinate_system_id',frame, ...
        'material','PEC','placement','endpoints','start_m',A,'end_m',B,'radius_m',r(:),'member_id',(1:n)');
    s=StrutSet('validate',s);
case 'guided'
    [surface,id,o]=deal(varargin{:});surface=RotationalSymmetric(surface);bb=PanelSet('bounds',surface);
    validateattributes([o.value o.phi_deg o.theta_reference_z_m o.axis_z_m o.start_offset_m o.end_setback_m o.radius_m],{'numeric'},{'real','finite','numel',7});
    assert(ismember(o.count,[1 3 4]),'Guided sets have one, three or four members.');
    ang=@(r)atan2d(r,o.theta_reference_z_m-RotationalSymmetricEvaluate(surface,r));
    if strcmp(o.coordinate,'rho')
        rho=o.value;assert(rho>=bb(1)&&rho<=bb(2),'Mounting radius outside the metal rim.');
    elseif strcmp(o.coordinate,'theta')
        r=linspace(bb(1),bb(2),257);angles=ang(r);delta=diff(angles);
        assert(all(delta>0)||all(delta<0),'Theta is not unique on this surface; specify the radius.');
        assert(o.value>=min(angles)&&o.value<=max(angles),'Mounting theta outside the rim.');
        if o.value==angles(1),rho=bb(1);elseif o.value==angles(end),rho=bb(2);
        else,rho=fzero(@(v)ang(v)-o.value,bb);end
    else,error('StrutSet:Coordinate','Choose rho or theta.');end
    assert(rho>0||o.count==1,'Multiple coincident axial struts are not a set.');
    phi=o.phi_deg+(0:o.count-1)'*360/o.count;
    P=[rho*cosd(phi) rho*sind(phi) repmat(RotationalSymmetricEvaluate(surface,rho),o.count,1)];
    Q=repmat([0 0 o.axis_z_m],o.count,1);L=sqrt(sum((Q-P).^2,2));
    assert(all(L>0)&&all(L-o.start_offset_m-o.end_setback_m>0),'Offsets eliminate the strut.');
    u=(Q-P)./L;
    s=StrutSet('manual',id,surface.coordinate_system_id,P+o.start_offset_m*u,Q-o.end_setback_m*u,o.radius_m);
    s.placement='guided';s.surface_id=surface.id;s.settings=o;s.rho_m=rho;s.theta_deg=ang(rho);
case 'validate'
    s=varargin{1};assert(isscalar(s)&&strcmp(s.kind,'pec_strut_set')&&strcmp(s.material,'PEC'));
    assert(ischar(s.id)&&~isempty(strtrim(s.id))&&ischar(s.coordinate_system_id)&&~isempty(strtrim(s.coordinate_system_id)));
    n=size(s.start_m,1);assert(n>0&&isequal(size(s.start_m),[n 3])&&isequal(size(s.end_m),[n 3])&&isequal(size(s.radius_m),[n 1]));
    v=[s.start_m(:);s.end_m(:);s.radius_m];assert(isreal(v)&&all(isfinite(v))&&all(s.radius_m>0)&&all(sum((s.end_m-s.start_m).^2,2)>0));
    assert(isequal(s.member_id,(1:n)'),'Strut member IDs must be unique and consecutive.');
case 'frame'
    v=varargin{1};u=v(:)/norm(v);assert(all(isfinite(u)));
    [~,i]=min(abs(u));v=zeros(3,1);v(i)=1;x=v-u*(u.'*v);x=x/norm(x);s=[x cross(u,x) u];
otherwise,error('StrutSet:Action','Unknown action: %s',action);
end
end
