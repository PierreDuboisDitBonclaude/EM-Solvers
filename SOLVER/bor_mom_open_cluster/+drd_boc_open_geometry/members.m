function [list,frame]=members(source,kind)
% Coordinates supplied per member are mapped into the cluster frame, not joined.
I=struct('rotation_to_global',eye(3),'translation_to_global_m',[0 0 0]);
list=source.members;if isstruct(list),list=num2cell(list);end
assert(iscell(list)&&~isempty(list),'Supply at least one BOR member.');
frame=I;if isfield(source,'frame'),frame=source.frame;elseif isfield(list{1},'frame'),frame=list{1}.frame;end
[R,t]=axes_of(frame);ids=cell(1,numel(list));
for i=1:numel(list)
    m=list{i};assert(isstruct(m)&&isfield(m,'profile_rho_z_m'),'Missing member meridian.');
    if isfield(m,'surface_kind'),assert(strcmp(m.surface_kind,kind),'Cannot mix open and closed cluster members.');end
    q=m.profile_rho_z_m;assert(isnumeric(q)&&isreal(q)&&size(q,2)==2&&size(q,1)>=2&&all(isfinite(q(:)))&&all(q(:,1)>=0),'Invalid rho/z meridian.');
    tol=1e-12*max(1,max(abs(q(:))));
    if strcmp(kind,'open')
        assert(norm(q(1,:)-q(end,:))>tol && (q(1,1)>tol||q(end,1)>tol),'An open member must have a free rim.');
    end
    if isfield(m,'options')
        allowed={'meridian_segment_count','profile_subdivisions','edge_grading_power','edge_grading_ratio','closed_thickness_m','closed_offset_sign'};
        assert(isstruct(m.options)&&isscalar(m.options)&&all(ismember(fieldnames(m.options),allowed)),'Only meridian mesh and shell settings are member-specific.');
    end
    id=sprintf('member_%d',i);if isfield(m,'id'),id=char(m.id);end
    assert(~isempty(id)&&~any(strcmp(id,ids(1:i-1))),'Duplicate or empty cluster member ID.');ids{i}=id;m.id=id;
    f=frame;if isfield(m,'frame'),f=m.frame;end
    [A,b]=axes_of(f);delta=(b-t)*R;axis=R.'*A(:,3);
    assert(norm(axis(1:2))<1e-10 && norm(delta(1:2))<=1e-11*max(1,norm(b-t)),'BOR members must share one rotation axis.');
    m.axis_sign=sign(axis(3));m.shift=delta(3);
    list{i}=m;
end
end
function [R,t]=axes_of(f)
R=f.rotation_to_global;t=reshape(f.translation_to_global_m,1,3);
assert(isreal(R)&&isequal(size(R),[3 3])&&all(isfinite([R(:);t(:)]))&&norm(R.'*R-eye(3),'fro')<1e-10&&det(R)>0,'Invalid right-handed coordinate frame.');
end
