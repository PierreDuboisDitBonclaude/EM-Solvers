function [source, target, phys, info] = nufft_round_inputs(source, target, phys)
%NUFFT_ROUND_INPUTS Explicit precision boundary shared by CPU and GPU NUFFT.
started = tic;
info = struct('policy','round_to_fp64','compute_precision','fp64', ...
    'rounded_fields',{{}},'underflow_component_count',0);
[source, info] = convert(source, {{'xyz_m','xyz'},{'J_Apm','J'},{'dS_m2','dS'}}, 'source', info);
[target, info] = convert(target, {{'direction_xyz','direction'}, ...
    {'observation_radius_m','observation_radius'}}, 'target', info);
[phys, info] = convert(phys, {{'f'},{'k'},{'mu_0'},{'eta_0_imp'}}, 'phys', info);
% Unknown precision fields must not silently bypass the normal input checks.
drd_farfield.core.direct_precision_payload('reject', source, target, phys);
info.elapsed_seconds = toc(started);
if info.underflow_component_count > 0
    warning('farfield_from_currents:FP64Underflow', ...
        '%d real/imaginary input components lost range on conversion to FP64 (subnormal or zero).', ...
        info.underflow_component_count);
end
end

function [s, info] = convert(s, specifications, section, info)
for j = 1:numel(specifications)
    names = specifications{j}; key = '';
    for k = 1:numel(names)
        for suffix = {'_precision_components','_mantissa_exponent'}
            candidate = [names{k}, suffix{1}];
            if isfield(s,candidate) && ~isempty(s.(candidate)), key = candidate; break; end
        end
        if ~isempty(key), break; end
    end
    if isempty(key)
        for k = 1:numel(names)
            if isfield(s,names{k}), key = names{k}; break; end
        end
    end
    if isempty(key), continue; end
    input = s.(key);
    payload = drd_farfield.core.direct_precision_payload('read', input);
    [value, underflow] = drd_farfield.core.precision_round_fp64(payload);
    if ~isnumeric(input) || ~strcmp(key,names{1})
        info.rounded_fields{end+1} = [section '.' key];
    end
    info.underflow_component_count = info.underflow_component_count + underflow;
    for k = 1:numel(names)
        for suffix = {'','_precision_components','_mantissa_exponent'}
            candidate = [names{k}, suffix{1}];
            if isfield(s,candidate), s = rmfield(s,candidate); end
        end
    end
    s.(names{1}) = value;
end
end
