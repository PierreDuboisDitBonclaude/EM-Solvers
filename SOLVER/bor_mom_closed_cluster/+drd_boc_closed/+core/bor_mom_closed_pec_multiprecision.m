function [result, info] = bor_mom_closed_pec_multiprecision( ...
        source, target, phys, options, precision)
%BOR_MOM_CLOSED_PEC_MULTIPRECISION Precise solve of the assembled modal LGS.
core_root=fileparts(mfilename('fullpath'));
root=fileparts(core_root);

operation=text_option(options,'operation','solve');started=tic;
if ~strcmp(operation,'solve')
    fallback=options;fallback.precision='fp64_scaled';
    [result,base_info]=drd_boc_closed.backends.mcode.fp64_scaled.bor_mom_closed_pec_fp64_scaled(source,target,phys,fallback);
    info=struct('algorithm','dense_modal_rwg','backend','mcode_serial', ...
        'precision',precision,'operation',operation,'elapsed_seconds',toc(started), ...
        'backend_detail',struct('postprocessing_precision','fp64_scaled', ...
        'base_info',base_info));
    return;
end
base=options;base.precision='fp64_scaled';base.backend='mcode_serial';
if isfield(base,'backend_function'),base=rmfield(base,'backend_function');end
[result,base_info]=drd_boc_closed.backends.mcode.fp64_scaled.bor_mom_closed_pec_fp64_scaled(source,target,phys,base);
if strcmp(precision,'mpfr')

    solver=@drd_boc_closed.backends.native_cpu.mpfr.bor_closed_mpfr_native;
else

    solver=@drd_boc_closed.backends.native_cpu.quad_double.bor_closed_qd_native;
end
[coefficients,components,residual,backend_detail]=solver( ...
    result.modal_impedance,result.modal_rhs,precision,options);
result.modal_coefficients=coefficients;
result.edge_coefficients=reconstruct_edges(result.mesh,result.m_values,coefficients);
result.face_current_xyz=sample_face_currents(result.mesh,result.edge_coefficients);
current_options=struct('operation','currents');
if isfield(options,'field_quadrature_order')
    current_options.quadrature_order=options.field_quadrature_order;
end
[result.current_surface,~]=drd_boc_closed.backends.mcode.fp64_scaled.bor_mom_closed_pec_fp64_scaled( ...
    struct('solution',result),struct(),phys,current_options);
result.diagnostics.modal_relative_residual=residual;
result.diagnostics.linear_solve_precision=precision;
result.diagnostics.matrix_assembly_precision='fp64';
result.diagnostics.multiprecision_backend=backend_detail;
if logical(option(options,'return_precision_components',false))&&~isempty(components)
    result.modal_coefficients_precision_components=components;
end
info=struct('algorithm','dense_modal_rwg','backend','native_cpu_openmp', ...
    'precision',precision,'operation',operation,'elapsed_seconds',toc(started), ...
    'backend_detail',backend_detail,'base_assembly_info',base_info, ...
    'multiprecision_scope','complex modal linear solve and residual');
end

function coefficients=reconstruct_edges(mesh,modes,modal)
coefficients=complex(zeros(mesh.basis_count,1));
for orbit=1:mesh.orbit_count
 for sector=1:mesh.phi_count
  phi=2*pi*(sector-1)/mesh.phi_count;value=0;
  for mode_index=1:numel(modes)
   value=value+exp(1i*modes(mode_index)*phi)*modal(orbit,mode_index);
  end
  edge=mesh.orbit_edge_index(orbit,sector);
  coefficients(edge)=coefficients(edge)+mesh.orbit_basis_sign(orbit,sector)*value;
 end
end
end

function current=sample_face_currents(mesh,coefficients)
current=complex(zeros(size(mesh.faces,1),3));point=mesh.face_centroid;
for edge=1:mesh.basis_count
 item=mesh.basis(edge);
 for support=1:2
  face=item.faces(support);alpha=item.support_sign(support)*item.length/(2*mesh.face_area(face));
  opposite=mesh.vertices(item.opposite(support),:);
  current(face,:)=current(face,:)+coefficients(edge)*alpha*(point(face,:)-opposite);
 end
end
end

function value=text_option(input,name,fallback),value=lower(strtrim(char(option(input,name,fallback))));end
function value=option(input,name,fallback),value=fallback;if isstruct(input)&&isfield(input,name)&&~isempty(input.(name)),value=input.(name);end,end
