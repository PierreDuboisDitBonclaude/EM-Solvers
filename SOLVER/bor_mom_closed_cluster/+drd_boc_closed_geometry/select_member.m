function s=select_member(s,id)
% Keep the *coupled* currents on just one member; never solve it in isolation.
native=isfield(s,'topology');if native,m=s.topology;else,m=s.mesh;end
i=find(strcmp(id,m.member_ids),1);assert(~isempty(i),'Unknown cluster member ID.');
keep=false(size(s.modal_coefficients,1),1);keep(m.member_orbits{i})=true;
s.modal_coefficients(~keep,:)=0;
if ~native
 e=m.orbit_edge_index(~keep,:);s.edge_coefficients(e(:))=0;
end
surf=s.current_surface;nf=sum(cellfun(@numel,m.member_faces));n=size(surf.x_global,1)/nf;
mask=repelem(ismember((1:nf)',m.member_faces{i}),n);
s.current_surface.current.j_xyz(~mask,:)=0;
end
