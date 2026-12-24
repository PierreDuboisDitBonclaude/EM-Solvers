function payload = green_current_payload(source)
%GREEN_CURRENT_PAYLOAD Preserve canonical per-value or per-limb binary exponents.
payload=[];
if isfield(source,'J_precision_components') && ~isempty(source.J_precision_components)
    payload=source.J_precision_components;
elseif isfield(source,'J_mantissa_exponent') && ~isempty(source.J_mantissa_exponent)
    payload=source.J_mantissa_exponent;
elseif isfield(source,'J_Apm') && isstruct(source.J_Apm)
    payload=source.J_Apm;
end
if ~isempty(payload)
    p=drd_boc_closed_green.core.green_precision_payload('read',payload);
    payload=drd_boc_closed_green.core.green_precision_payload('pack',p,p.value_size);
end
end
