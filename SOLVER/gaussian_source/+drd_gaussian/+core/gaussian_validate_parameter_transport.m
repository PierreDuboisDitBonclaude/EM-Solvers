function gaussian_validate_parameter_transport(source,target,phys)
%GAUSSIAN_VALIDATE_PARAMETER_TRANSPORT Do not silently ignore precise inputs.
parameters={'position_xyz_m','rotation_local_to_global','taper_db', ...
    'taper_angle_deg','radiated_power_w','xyz_m','normal_xyz','k','eta_0_imp'};
for owner={source,target,phys}
    if ~isstruct(owner{1}), continue; end
    for parameter=parameters
        for suffix={'_precision_components','_mantissa_exponent'}
            name=[parameter{1} suffix{1}];
            if isfield(owner{1},name) && ~isempty(owner{1}.(name))
                error('gaussian_source:ParameterPrecisionUnsupported', ...
                    'Precise parameter %s is not supported; ordinary doubles are promoted.',name);
            end
        end
    end
end
end
