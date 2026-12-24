function [source,target,phys,options] = green_prepare_parameters(source,target,phys,options)
%GREEN_PREPARE_PARAMETERS Keep precise values authoritative and expose only a display view.
source=prepare(source,{'xyz_m','dS_m2','axis_origin_xyz_m','axis_rotation_local_to_global'});
target=prepare(target,{'xyz_m','normal_xyz','dS_m2'});
phys=prepare(phys,{'f','k','mu_0'});
options=prepare(options,{'axis_origin','axis_rotation'});
payload=drd_bor_closed_green.core.green_current_payload(source);
if ~isempty(payload)
    p=drd_bor_closed_green.core.green_precision_payload('read',payload);
    source.J_precision_components=drd_bor_closed_green.core.green_precision_payload('pack',p,p.value_size);
    source.J_Apm=complex(zeros(p.value_size));
end
end

function s=prepare(s,names)
for item=names
    name=item{1};
    has=isfield(s,[name '_precision_components']) || isfield(s,[name '_mantissa_exponent']) || ...
        (isfield(s,name) && isstruct(s.(name)));
    if ~has, continue; end
    p=drd_bor_closed_green.core.green_precision_payload('quantity',s,name,{},[]);
    s.([name '_precision_components'])=drd_bor_closed_green.core.green_precision_payload('pack',p,p.value_size);
    s.(name)=drd_bor_closed_green.core.green_precision_payload('double',p);
end
end
