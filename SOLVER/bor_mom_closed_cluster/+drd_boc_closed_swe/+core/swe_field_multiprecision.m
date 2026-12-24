function [result, info] = swe_field_multiprecision( ...
        model, target, phys, options, precision)
%SWE_FIELD_MULTIPRECISION Preserve the public API around a precise evaluator.
core_root = fileparts(mfilename('fullpath'));
root = fileparts(core_root);

if ~isfield(options, 'point_evaluator_function') || ...
        isempty(options.point_evaluator_function)
    error('swe_field:MultiprecisionBackendMissing', ...
        'The selected precision requires an explicit point evaluator.');
end
[model,target,phys,options] = drd_boc_closed_swe.core.swe_field_prepare_inputs(model,target,phys,options);
[result, info] = drd_boc_closed_swe.backends.mcode.fp64_compat.swe_field_fp64_compat(model, target, phys, options);
[result, info] = drd_boc_closed_swe.core.swe_field_output_core( ...
    result, info, model, phys, options, precision);
if isfield(result,'xyz_m') && ~isempty(options.precision_inputs.xyz)
    result.xyz_m=drd_boc_closed_swe.core.swe_field_real_input('preview',options.precision_inputs.xyz);
    result.xyz_m_precision_components=options.precision_inputs.xyz;
end
for pair={{'normal_xyz','normal'},{'direction_xyz','direction'}, ...
        {'reference_origin_xyz_m','reference'},{'observation_radius_m','radius'}}
    names=pair{1};
    if isfield(result,names{1}) && ~isempty(options.precision_inputs.(names{2}))
        result.([names{1} '_precision_components'])=options.precision_inputs.(names{2});
        if any(strcmp(names{2},{'reference','radius'}))
            result.(names{1})=drd_boc_closed_swe.core.swe_field_real_input('preview',options.precision_inputs.(names{2}));
        end
    end
end
info.precision = precision;
info.backend = backend_name(options, info);
info.multiprecision_scope = ...
    ['scaled angular/radial recurrence, modal products and modal sums, ', ...
     'global rotation, reference phase and surface-current formation'];
end

function name = backend_name(options, info)
name = 'mcode_serial';
if isfield(options, 'backend') && ~isempty(options.backend)
    name = lower(strtrim(char(options.backend)));
elseif isfield(info, 'backend') && ~isempty(info.backend)
    name = lower(strtrim(char(info.backend)));
end
end
