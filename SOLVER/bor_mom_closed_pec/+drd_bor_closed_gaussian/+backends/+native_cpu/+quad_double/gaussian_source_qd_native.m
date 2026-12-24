function [E,H,J,detail] = gaussian_source_qd_native(source,xyz,normal,current,far,polarization,phys,options)
%GAUSSIAN_SOURCE_QD_NATIVE Legacy call signature, active scaled native physics.
target=struct('xyz_m',xyz,'normal_xyz',normal);
polarizations={'linear_x','linear_y','rhcp','lhcp'};
source.polarization=polarizations{polarization};
options.calculate_current=current; options.backend='native_cpu';
options.evaluation='near'; if far, options.evaluation='far'; end
[field,info]=drd_bor_closed_gaussian.core.gaussian_precision_compiled(source,target,phys,options,options.precision);
E=field.E_Vpm; H=field.H_Apm; J=field.J_Apm;
detail=info.backend_info; detail.evaluated_model=field.evaluated_model;
for name={'E_precision_components','H_precision_components','J_precision_components'}
    if isfield(field,name{1}), detail.(name{1})=field.(name{1}); end
end
detail.normalization_precision_components=info.normalization_precision_components;
detail.unnormalized_power_precision_components=info.unnormalized_power_precision_components;
end
