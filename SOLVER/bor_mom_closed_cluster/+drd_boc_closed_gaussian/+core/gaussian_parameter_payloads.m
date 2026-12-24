function [p,n,default_power] = gaussian_parameter_payloads(source,target,phys,options)
%GAUSSIAN_PARAMETER_PAYLOADS Read all geometry and physical quantities without rounding.
if nargin<4, options=struct(); end
q=@(s,key,fallback) drd_boc_closed_gaussian.core.gaussian_precision_payload('quantity',s,key,{},fallback);
p.xyz=q(target,'xyz_m',[]);
assert(numel(p.xyz.value_size)==2 && p.xyz.value_size(2)==3, ...
    'gaussian_source:Target','Target coordinates must be N-by-3.');
n=p.xyz.value_size(1);
p.position=q(source,'position_xyz_m',[0,0,0]);
p.rotation=q(source,'rotation_local_to_global',eye(3));
p.normal=q(target,'normal_xyz',zeros(n,3));
p.taper=q(source,'taper_db',-12);
p.angle=q(source,'taper_angle_deg',30);
p.k=q(phys,'k',[]);
p.eta=q(phys,'eta_0_imp',[]);
default_power=~any(isfield(source,{'radiated_power_w','radiated_power_w_precision_components', ...
    'radiated_power_w_mantissa_exponent'}));
p.power=q(source,'radiated_power_w',1);
names=fieldnames(p);
shapes=struct('xyz',[n,3],'position',[1,3],'rotation',[3,3],'normal',[n,3], ...
    'taper',[1,1],'angle',[1,1],'k',[1,1],'eta',[1,1],'power',[1,1]);
for index=1:numel(names)
    name=names{index}; value=p.(name);
    assert(~any(value.imag_components(:)),'gaussian_source:Parameter', ...
        'Geometry and physical parameters must be real.');
    assert(prod(value.value_size)==prod(shapes.(name)), ...
        'gaussian_source:Parameter','Invalid parameter dimensions.');
    value.value_size=shapes.(name); p.(name)=value;
end
drd_boc_closed_gaussian.core.gaussian_validate_selected_inputs(p,source,target,options);
end
