function [E,H,execution] = solve(source,target,phys,options)
%SOLVE Independent selected-precision M-code ring Green solver.
if ~any(strcmp(options.backend,{'mcode_serial','serial_mcode','mcode','serial'}))
    error('green_surface_transfer:ModalBackend','The M-code ring core is serial M-code only.');
end
options.algorithm='modal_ring';
[field,info]=drd_bor_closed_green.core.green_precision_mcode_core(source,target,phys,options,options.precision);
E=field.E_Vpm; H=field.H_Apm;
execution=info.backend_info;
execution.precision_output=struct();
for name={'E','H'}
    key=[name{1} '_precision_components'];
    if isfield(field,key), execution.precision_output.(name{1})=field.(key); end
end
end
