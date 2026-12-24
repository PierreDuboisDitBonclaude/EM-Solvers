function [result,info] = swe_field_compiled_output_core(result,info,model,phys,options)
%SWE_FIELD_COMPILED_OUTPUT_CORE Marshal retained fields to the selected hardware.
started=tic;
detail = info.evaluation.backend_detail;
operation = lower(char(info.operation));
names = {'near','surface','far_pattern','far_at_radius','far_grid'};
meta.operation = find(strcmp(operation,names),1)-1;
if isempty(meta.operation), error('swe_field:Operation','Unknown output operation.'); end
if isfield(options,'precision_inputs')
    p=options.precision_inputs;
    meta.rotation=p.rotation; meta.origin=p.origin; meta.center=p.center;
    meta.global_center=p.global_center; meta.reference=p.reference;
    meta.k=p.k; meta.f=p.f; meta.c=p.c;
    meta.derive_k=p.k_mode==0; meta.k_mode=p.k_mode; meta.lambda=p.lambda;
else
    frame=model; meta.global_center=false;
    if isfield(model,'frame_precision'), frame=model.frame_precision; meta.global_center=true; end
    meta.rotation=pick(frame,'rotation_local_to_global',model.rotation_local_to_global);
    meta.origin=pick(frame,'translation_xyz_m',model.translation_xyz_m);
    if meta.global_center, meta.center=pick(frame,'center_xyz_m',model.center_xyz_m);
    else, meta.center=pick(model.plan,'center_xyz_m',model.plan.center_xyz_m); end
    meta.reference=pick(options,'reference_origin_xyz_m',[0 0 0]);
    meta.k=pick(phys,'k',phys.k); meta.derive_k=~drd_bor_closed_swe.core.swe_field_real_input('has_payload',phys,'k');
    meta.f=pick(phys,'f',phys.f); meta.c=pick(phys,'c',phys.c);
end
target = struct();
if isfield(options,'precision_original_target'), target = options.precision_original_target;
elseif isfield(options,'precision_target'), target = options.precision_target; end
if any(strcmp(operation,{'far_pattern','far_at_radius'}))
    meta.direction = pick(target,{'direction_xyz','direction'},result.direction_xyz);
end
if strcmp(operation,'far_grid')
    meta.ps = result.grid.ps; meta.ts = result.grid.ts; meta.mu = result.grid.mu;
end
if strcmp(operation,'far_at_radius')
    radius = drd_bor_closed_swe.core.swe_field_real_input('select',target,{'observation_radius_m','radius_m'});
    if isempty(radius), radius = drd_bor_closed_swe.core.swe_field_real_input('select',options,{'observation_radius_m','radius_m'}); end
    if isempty(radius), radius = result.observation_radius_m; end
    meta.radius = drd_bor_closed_swe.core.swe_field_real_input('canonical',radius);
end
if strcmp(operation,'surface')
    meta.normal = pick(target,{'normal_xyz','normal'},result.normal_xyz);
end
root = fileparts(fileparts(mfilename('fullpath')));
host='matlab'; suffix='mex';
if exist('OCTAVE_VERSION','builtin')~=0, host='octave'; suffix='oct'; end
precision=options.precision;
limbs=detail.E_precision_components.component_count;
workers=0; if isfield(options,'native_worker_count'), workers=options.native_worker_count; end
if strcmp(precision,'mpfr')
    backend=drd_bor_closed_swe.resource_path(root,'backends','native_cpu','mpfr');

    [e,h,j]=drd_bor_closed_swe.native('call', 'core/swe_field_compiled_output_core.m', ['swe_field_mpfr_' suffix],'output',detail.E_precision_components, ...
        detail.H_precision_components,meta,detail.precision_bits,drd_bor_closed_swe.resource_path(backend,'runtime','windows-x64-threadsafe'));
    e=compact_exponents(e); h=compact_exponents(h); j=compact_exponents(j);
    detail.output_implementation='native_mpfr_output_core';
elseif strcmp(options.backend,'cuda')
    backend=drd_bor_closed_swe.resource_path(root,'backends','cuda');

    library=drd_bor_closed_swe.resource_path(backend,'bin','swe_field_cuda_precision_backend.dll');
    [e,h,j]=drd_bor_closed_swe.native('call', 'core/swe_field_compiled_output_core.m', 'swe_field_cuda_precision_mex', library,'output',detail.E_precision_components, ...
        detail.H_precision_components,meta,limbs);
    detail.output_implementation='cuda_scaled_output_core';
else
    backend=drd_bor_closed_swe.resource_path(root,'backends','native_cpu',precision);

    if limbs==1, impl=['swe_field_fp64_scaled_' suffix]; else, impl=['swe_field_qd_' suffix]; end
    [e,h,j,used]=drd_bor_closed_swe.native('call', 'core/swe_field_compiled_output_core.m', impl,'output',detail.E_precision_components, ...
        detail.H_precision_components,meta,limbs,workers);
    detail.output_threads_used=used;
    detail.output_implementation='native_scaled_output_core';
end
detail.E_precision_components = e; detail.H_precision_components = h;
detail.mantissa_exponent_propagated_to_output = true;
detail.precision_output_frame = 'global_output';
if isfield(detail,'scaled_output'), detail = rmfield(detail,'scaled_output'); end
if flag(options,'return_scaled_output',false)
    detail.scaled_output = struct('format','BASE2_SCALED_COMPLEX_FP64','frame','global_output', ...
        'E',scaled_preview(e),'H',scaled_preview(h));
end
if any(strcmp(operation,{'far_pattern','far_grid'}))
    ek = 'E_radiation_V'; hk = 'H_radiation_A';
else
    ek = 'E_Vpm'; hk = 'H_Apm';
end
if flag(options,'calculate_electric',true)
    result.(ek) = preview(e); result.E_precision_components = e;
else, result.(ek) = []; end
if flag(options,'calculate_magnetic',true)
    result.(hk) = preview(h); result.H_precision_components = h;
else, result.(hk) = []; end
if strcmp(operation,'surface')
    result.J_Apm = preview(j); result.J_precision_components = j;
    detail.J_precision_components = j;
end
detail.output_elapsed_seconds=toc(started);
info.evaluation.backend_detail = detail;
end

function p=compact_exponents(p)
% Keep the historical common-exponent form only when every limb round-trips.
for part={'real','imag'}
    components=[part{1} '_components']; exponents=[part{1} '_exponent2'];
    m=p.(components); original=double(p.(exponents));
    active=original; active(m==0)=-Inf;
    common=max(active,[],3); common(~isfinite(common))=0;
    relative=bsxfun(@minus,original,common);
    scaled=pow2(m,relative);
    restored=pow2(scaled,-relative);
    if all(isfinite(scaled(:))) && all(restored(:)==m(:))
        p.(components)=scaled; p.(exponents)=int64(common);
    end
end
end

function p = pick(s,names,fallback)
v = drd_bor_closed_swe.core.swe_field_real_input('select',s,names);
if isempty(v), v = fallback; end
p = drd_bor_closed_swe.core.swe_field_real_input('canonical',v);
end
function v = preview(p)
v=complex(sum(pow2(p.real_components,expanded_exponents(p,'real_exponent2')),3), ...
    sum(pow2(p.imag_components,expanded_exponents(p,'imag_exponent2')),3));
end
function v = scaled_preview(p)
re=expanded_exponents(p,'real_exponent2'); ie=expanded_exponents(p,'imag_exponent2');
e=max(max(re,[],3),max(ie,[],3));
v=struct('mantissa',complex(sum(pow2(p.real_components,bsxfun(@minus,re,e)),3), ...
    sum(pow2(p.imag_components,bsxfun(@minus,ie,e)),3)),'exponent2',e);
end
function e=expanded_exponents(p,key)
e=double(p.(key));
if size(e,3)==1, e=repmat(e,1,1,p.component_count); end
end
function v = flag(s,k,d)
v = d; if isfield(s,k), v = logical(s.(k)); end
end
