function [E,H,detail] = swe_prepared_precision_points(Q,N,radius,theta,phi,phys,alpha,options)
%SWE_PREPARED_PRECISION_POINTS Selected-m Scaled/DD/QD CUDA point evaluation.
precision=options.precision;
state=option(options,'prepared_state',[]);
retained=option(options,'Q_precision',[]);
if isempty(state)
    model=struct('Q',Q,'order_N',N,'Q_precision',retained);
    state=drd_swe_field.backends.cuda.prepared_precision.swe_prepared_precision_prepare(model,options);
elseif ~isstruct(state)||~isfield(state,'format_id')|| ...
        ~strcmp(state.format_id,'drd_swe_sparse_precision_cuda_v1')||state.N~=N|| ...
        ~strcmp(state.precision,precision)||~isequaln(state.source_Q,Q)||~isequaln(state.source_Q_precision,retained)
    error('swe_field:PreparedStateMismatch','Prepared state does not match the current coefficients/precision.');
end
operation=option(options,'operation','near');
far=any(strcmp(operation,{'far','far_pattern','far_at_radius','far_grid'}));
if strcmp(state.variant,'sparse_m_farfield')&&~far
    error('swe_field:PreparedVariant','sparse_m_farfield requires a far-field operation.');
end
batch=option(options,'prepared_point_batch_size',4096);
if ~isnumeric(batch)||~isscalar(batch)||~isfinite(batch)||batch<1||batch~=fix(batch)
    error('swe_field:PreparedBatch','Target batch size must be a positive integer.');
end
cuda_root=fileparts(fileparts(mfilename('fullpath')));
library=drd_swe_field.resource_path(cuda_root,'bin','swe_field_sparse_precision_backend.dll');
if exist('OCTAVE_VERSION','builtin'),environment='octave';else,environment='matlab';end
entry=['drd_swe_field.backends.cuda.bin.' environment '.swe_field_sparse_precision_mex'];
if isempty(which(entry))||exist(library,'file')~=2
    error('swe_field:CUDABackendMissing','Build with drd_swe_field.backends.cuda.build_swe_field_sparse_precision.');
end
L=state.component_count;count=numel(radius);
[E,H,er,ei,hr,hi,ere,eie,hre,hie,timing]=feval(entry,library,double(N),double(L),state.m, ...
    state.packed_real,state.packed_real_exponent,state.packed_imag,state.packed_imag_exponent, ...
    drd_swe_field.core.swe_field_geometry_input(radius,options,phys),double(theta(:)),double(phi(:)),logical(far),double(batch));
detail=struct('implementation','prepared_cuda_sparse_m_precision','backend','cuda','precision',precision, ...
    'point_count',count,'active_m_count',numel(state.m),'sparse_input_expanded',false, ...
    'precision_payload_used',~isempty(retained),'mantissa_exponent_propagated',true, ...
    'parallel_execution',true,'elapsed_seconds',timing(1),'point_batch_size',timing(2), ...
    'E_precision_components',payload(er,ei,ere,eie,count,L), ...
    'H_precision_components',payload(hr,hi,hre,hie,count,L));
end

function p=payload(r,i,re,ie,count,L)
p=struct('real_components',reshape(r,count,3,L),'imag_components',reshape(i,count,3,L), ...
    'real_exponent2',int64(re),'imag_exponent2',int64(ie),'component_count',L);
end
function v=option(s,key,fallback)
v=fallback;if isfield(s,key)&&~isempty(s.(key)),v=s.(key);end
end
