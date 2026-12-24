function [buffer,backend_radius] = imported_swe_precision_inputs(field,grid,radius,phys,options)
%IMPORTED_SWE_PRECISION_INPUTS Private mantissa/exponent buffer, never previews.
% Rows: f,c,eps,mu,k,Y,Z,lambda,radius,reference radius,CUT start/step/phi,
% k selector,Y selector,original f,theta nodes,phi nodes. Columns: L limbs,L exponents.
L = drd_import.core.imported_swe_field_payload('layout',options);
backend_radius=radius;
if isfield(phys,'precision_radius'),backend_radius=1;end
values = cell(16,1);
names = {'f','c','eps_0','mu_0','k','eta_0_admit','eta_0_imp','lambda'};
original=phys;
if isfield(phys,'precision_input_phys'),original=phys.precision_input_phys;end
for k=1:8, values{k} = drd_import.core.imported_swe_real_input('get',original,names{k}); end
values{1}=drd_import.core.imported_swe_real_input('get',phys,'f');
if isinf(radius), radius = 1; end
values{9} = radius;
if isfield(phys,'precision_radius'), values{9} = phys.precision_radius; end
values{10} = 0;
if isfield(field,'precision_radius_normalization'), values{10} = field.precision_radius_normalization; end
values{11} = 0; values{12} = 0; values{13} = grid.precision_sampling(5);
if isfield(field,'precision_theta_ramp')
    values{11} = field.precision_theta_ramp(1); values{12} = field.precision_theta_ramp(2);
end
values{14} = 0; values{15} = 0;
if drd_import.core.imported_swe_real_input('has_payload',original,'k'), values{14}=1;
elseif drd_import.core.imported_swe_real_input('has_payload',original,'lambda'), values{14}=2; end
if drd_import.core.imported_swe_real_input('has_payload',original,'eta_0_admit'), values{15}=1;
elseif drd_import.core.imported_swe_real_input('has_payload',original,'eta_0_imp'), values{15}=2; end
values{16} = values{1};
if isfield(phys,'precision_original_f'), values{16}=phys.precision_original_f; end
buffer = zeros(16+grid.ts+grid.ps,2*L);
for k=1:16
    row = drd_import.core.imported_swe_real_input('pack',values{k},L);
    if size(row,1)~=1, error('imported_swe:PhysicalInput','Physical metadata must be scalar.'); end
    buffer(k,:) = row;
end
for name = {'theta','phi'}
    key = ['precision_' name{1} '_payload'];
    if isfield(grid,key), value=grid.(key); else, value=grid.(['precision_' name{1}]); end
    rows = 16+(1:grid.ts);
    if strcmp(name{1},'phi'), rows=16+grid.ts+(1:grid.ps); end
    buffer(rows,:) = drd_import.core.imported_swe_real_input('pack',value,L);
end
end
