function [model,target,phys,options] = swe_field_prepare_inputs(model,target,phys,options)
%SWE_FIELD_PREPARE_INPUTS Separate public previews from authoritative inputs.
L = drd_bor_closed_swe.core.swe_field_real_input('layout',options);
raw_target = target;
if isnumeric(target)
    if isfield(options,'operation') && any(strcmp(options.operation,{'far','far_pattern','far_at_radius'}))
        target=struct('direction_xyz',target);
    else, target=struct('xyz_m',target); end
end
inputs = struct();
[inputs.xyz,target.xyz_m] = resolve(target,{'xyz_m','xyz'},[]);
[inputs.direction,target.direction_xyz] = resolve(target,{'direction_xyz','direction'},[]);
[inputs.normal,target.normal_xyz] = resolve(target,{'normal_xyz','normal'},[]);
[inputs.radius,target.observation_radius_m] = resolve(target,{'observation_radius_m','radius_m'},[]);
if isempty(inputs.radius)
    [inputs.radius,options.observation_radius_m] = resolve(options,{'observation_radius_m','radius_m'},1);
end
reference=drd_bor_closed_swe.core.swe_field_real_input('select',options,'reference_origin_xyz_m');
target_reference=drd_bor_closed_swe.core.swe_field_real_input('select',target,'reference_origin_xyz_m');
if isempty(reference), reference=target_reference;
elseif ~isempty(target_reference) && ~isequal(drd_bor_closed_swe.core.swe_field_real_input('canonical',reference),drd_bor_closed_swe.core.swe_field_real_input('canonical',target_reference))
    error('swe_field:PhysicalInputConflict','Conflicting reference origins in target and options.');
end
if isempty(reference), reference=[0 0 0]; end
inputs.reference=drd_bor_closed_swe.core.swe_field_real_input('canonical',reference);
options.reference_origin_xyz_m=drd_bor_closed_swe.core.swe_field_real_input('preview',inputs.reference);
frame = model;
if isfield(model,'frame_precision')
    retained = model.frame_precision;
    for key = {'rotation_local_to_global','translation_xyz_m','center_xyz_m'}
        explicit = drd_bor_closed_swe.core.swe_field_real_input('select',model,key{1});
        if ~isstruct(explicit) && isfield(retained,key{1}), frame.(key{1}) = retained.(key{1}); end
    end
end
[inputs.rotation,model.rotation_local_to_global] = resolve(frame,'rotation_local_to_global',eye(3));
[inputs.origin,model.translation_xyz_m] = resolve(frame,'translation_xyz_m',[0 0 0]);
inputs.global_center = drd_bor_closed_swe.core.swe_field_real_input('has_payload',frame,'center_xyz_m') || ...
    (isfield(model,'frame_precision') && isfield(model.frame_precision,'center_xyz_m'));
if inputs.global_center
    [inputs.center,model.center_xyz_m] = resolve(frame,'center_xyz_m',model.center_xyz_m);
    model.plan.center_xyz_m = (model.center_xyz_m-model.translation_xyz_m)*model.rotation_local_to_global;
else
    [inputs.center,model.plan.center_xyz_m] = resolve(model.plan,'center_xyz_m',model.plan.center_xyz_m);
end
physics_names = {'f','c','k','lambda','eps_0','mu_0','eta_0_admit','eta_0_imp'};
raw_phys = phys;
if isfield(model.plan,'phys_precision')
    retained = model.plan.phys_precision;
    for key = physics_names
        if ~drd_bor_closed_swe.core.swe_field_real_input('has_payload',phys,key{1})
            candidate = drd_bor_closed_swe.core.swe_field_real_input('select',retained,key{1});
            if ~isempty(candidate), raw_phys.(key{1}) = drd_bor_closed_swe.core.swe_field_real_input('canonical',candidate); end
        end
    end
end
inputs.k_mode = 0;
if drd_bor_closed_swe.core.swe_field_real_input('has_payload',raw_phys,'k'), inputs.k_mode = 1;
elseif drd_bor_closed_swe.core.swe_field_real_input('has_payload',raw_phys,'lambda'), inputs.k_mode = 2; end
inputs.eta_mode=0;
if drd_bor_closed_swe.core.swe_field_real_input('has_payload',phys,'eta_0_imp'), inputs.eta_mode=2;
elseif drd_bor_closed_swe.core.swe_field_real_input('has_payload',phys,'eta_0_admit'), inputs.eta_mode=1;
elseif drd_bor_closed_swe.core.swe_field_real_input('has_payload',raw_phys,'eta_0_imp'), inputs.eta_mode=2;
elseif drd_bor_closed_swe.core.swe_field_real_input('has_payload',raw_phys,'eta_0_admit'), inputs.eta_mode=1; end
for key = physics_names
    [inputs.(key{1}),phys.(key{1})] = resolve(raw_phys,key{1},[]);
    sign=drd_bor_closed_swe.core.swe_field_real_input('sign',inputs.(key{1}));
    if ~isscalar(sign) || sign<=0, error('swe_field:Physics','phys.%s must be positive real.',key{1}); end
end
model_f=drd_bor_closed_swe.core.swe_field_real_input('select',model.plan.phys,'f');
if isfield(model.plan,'phys_precision')
    retained_f=drd_bor_closed_swe.core.swe_field_real_input('select',model.plan.phys_precision,'f');
    if ~isempty(retained_f), model_f=retained_f; end
end
a=drd_bor_closed_swe.core.swe_field_real_input('scaled_preview',inputs.f); b=drd_bor_closed_swe.core.swe_field_real_input('scaled_preview',model_f);
common=max(a.exponent2,b.exponent2);
aa=pow2(a.mantissa,a.exponent2-common); bb=pow2(b.mantissa,b.exponent2-common);
if abs(aa-bb)>1e-10*max(abs(aa),abs(bb)), error('swe_field:Frequency','SWE model and phys frequencies differ.'); end
[inputs.minimum_valid_radius_m,model.minimum_valid_radius_m] = resolve(model, ...
    {'minimum_valid_radius_m','minimum_sphere_radius_m','minimum_sphere_radius'},model.minimum_valid_radius_m);
if drd_bor_closed_swe.core.swe_field_real_input('sign',inputs.minimum_valid_radius_m)<0
    error('swe_field:Validity','Minimum valid radius must be nonnegative.');
end
if ~isscalar(drd_bor_closed_swe.core.swe_field_real_input('sign',inputs.radius)) || drd_bor_closed_swe.core.swe_field_real_input('sign',inputs.radius)<=0
    error('swe_field:Radius','Observation radius must be positive.');
end
for key = {'minimum_sphere_radius_m'}
    value = drd_bor_closed_swe.core.swe_field_real_input('select',model,key{1});
    if ~isempty(value)
        inputs.(key{1}) = drd_bor_closed_swe.core.swe_field_real_input('canonical',value);
        model.(key{1}) = drd_bor_closed_swe.core.swe_field_real_input('preview',value);
    end
end
fields = fieldnames(inputs);
for k = 1:numel(fields)
    p = inputs.(fields{k});
    if isstruct(p) && isfield(p,'component_count') && p.component_count>L
        error('swe_field:PhysicalPrecisionLoss', ...
            '%s has %d components but selected arithmetic accepts %d.',fields{k},p.component_count,L);
    end
end
for key={'xyz_m','direction_xyz','normal_xyz','observation_radius_m'}
    if isfield(target,key{1}) && isempty(target.(key{1})), target=rmfield(target,key{1}); end
end
% These bounded previews only serve the historical result layout and validation.
% Selected kernels always read precision_inputs, including out-of-double ranges.
for key={'xyz_m','direction_xyz','normal_xyz','observation_radius_m'}
    if isfield(target,key{1}), target.(key{1})=bounded(target.(key{1})); end
end
for key={'direction_xyz','normal_xyz'}
    if isfield(target,key{1})
        if strcmp(key{1},'direction_xyz'), p=inputs.direction; else, p=inputs.normal; end
        target.(key{1})=direction_preview(p);
    end
end
if isfield(target,'observation_radius_m') && target.observation_radius_m==0
    target.observation_radius_m=realmin;
end
if isfield(options,'observation_radius_m') && options.observation_radius_m==0
    options.observation_radius_m=realmin;
end
model.translation_xyz_m=bounded(model.translation_xyz_m);
model.center_xyz_m=bounded(model.center_xyz_m);
model.plan.center_xyz_m=bounded(model.plan.center_xyz_m);
model.minimum_valid_radius_m=bounded(model.minimum_valid_radius_m);
options.reference_origin_xyz_m=bounded(options.reference_origin_xyz_m);
options.precision_inputs = inputs;
options.precision_target = target;
options.precision_original_target = raw_target;
end

function [p,preview] = resolve(s,names,fallback)
value = drd_bor_closed_swe.core.swe_field_real_input('select',s,names);
if isempty(value), value = fallback; end
if isempty(value), p = []; preview = []; return; end
p = drd_bor_closed_swe.core.swe_field_real_input('canonical',value);
preview = drd_bor_closed_swe.core.swe_field_real_input('preview',p);
end

function value=bounded(value)
value(isinf(value))=sign(value(isinf(value)))*realmax/16;
end
function value=direction_preview(p)
v=drd_bor_closed_swe.core.swe_field_real_input('scaled_preview',p); value=zeros(size(v.mantissa));
for row=1:size(value,1)
    active=v.mantissa(row,:)~=0;
    if ~any(active), error('swe_field:PhysicalInput','A direction or normal is zero.'); end
    exponent=max(v.exponent2(row,active));
    value(row,:)=pow2(v.mantissa(row,:),v.exponent2(row,:)-exponent);
end
end
