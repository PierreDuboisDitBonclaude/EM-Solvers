function m=join_mesh(parts,native)
% Reindex disjoint RWG supports without introducing any connecting triangle.
m=parts{1};nf=numel_faces(m,native);ne=numel_modes(m,native);
m.member_orbits={1:ne};m.member_faces={1:nf};
for i=2:numel(parts)
 p=parts{i};np=numel_modes(p,native);fp=numel_faces(p,native);
 m.member_orbits{i}=ne+(1:np);m.member_faces{i}=nf+(1:fp);
 if native
    off=max(m.edge_face_interval(:));p.edge_face_interval=p.edge_face_interval+off;
    for k=1:fp,p.faces(k).interval=p.faces(k).interval+off;end
    for key={'edge_centroid','edge_area','edge_opposite','edge_support_sign','edge_length','edge_vertices','edge_face_interval','edge_face_type','edge_face_sector'}
        name=key{1};m.(name)=[m.(name);p.(name)];
    end
    m.faces=[m.faces(:);p.faces(:)].';m.edge_count=ne+np;
 else
    nv=size(m.vertices,1);be=m.basis_count;
    for k=1:p.basis_count
        p.basis(k).vertices=p.basis(k).vertices+nv;p.basis(k).opposite=p.basis(k).opposite+nv;p.basis(k).faces=p.basis(k).faces+nf;
    end
    m.vertices=[m.vertices;p.vertices];m.faces=[m.faces;p.faces+nv];
    m.basis=[m.basis;p.basis];m.orbit_edge_index=[m.orbit_edge_index;p.orbit_edge_index+be];
    m.representative_edge=[m.representative_edge;p.representative_edge+be];
    for key={'face_area','face_centroid','orbit_basis_sign'},name=key{1};m.(name)=[m.(name);p.(name)];end
    m.basis_count=be+p.basis_count;m.boundary_edge_count=m.boundary_edge_count+p.boundary_edge_count;m.orbit_count=ne+np;
 end
 nf=nf+fp;ne=ne+np;
end
if native,m=rmfield(m,'profile');end
end
function n=numel_faces(p,native),if native,n=numel(p.faces);else,n=size(p.faces,1);end,end
function n=numel_modes(p,native),if native,n=p.edge_count;else,n=p.orbit_count;end,end
