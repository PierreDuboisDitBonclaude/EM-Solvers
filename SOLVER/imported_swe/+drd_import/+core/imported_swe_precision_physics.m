function output = imported_swe_precision_physics(mantissa,exponent)
%IMPORTED_SWE_PRECISION_PHYSICS Canonical resolved physical output payloads.
names={'f','c','eps_0','mu_0','k','eta_0_admit','eta_0_imp','lambda'};
L=numel(mantissa)/8;
mantissa=reshape(mantissa,8,1,L);exponent=reshape(exponent,8,1,L);
output=struct();
for k=1:8
    output.(names{k})=struct('real_components',mantissa(k,1,:), ...
        'imag_components',zeros(1,1,L),'real_exponent2',int64(exponent(k,1,:)), ...
        'imag_exponent2',zeros(1,1,L,'int64'),'component_count',L);
end
end
