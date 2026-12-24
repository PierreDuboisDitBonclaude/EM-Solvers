function [field,info] = green_surface_transfer_qd_native(source,target,phys,options)
%GREEN_SURFACE_TRANSFER_QD_NATIVE Adapter to the active scaled native physics core.
options.backend='native_cpu';
precision=options.precision;
[source,target,phys,options]=drd_boc_closed_green.core.green_prepare_parameters(source,target,phys,options);
drd_boc_closed_green.core.green_validate_selected_inputs(source,target,phys,options,precision);
[field,info]=drd_boc_closed_green.core.green_modal_compiled(source,target,phys,options,precision);
end
