function [polarization,far,current,model] = gaussian_precision_options(source,target,options)
%GAUSSIAN_PRECISION_OPTIONS Preserve established Gaussian option names and defaults.
evaluation=lower(char(option(options,'evaluation','near')));
if ~any(strcmp(evaluation,{'near','far'}))
    error('gaussian_source:Mode','Evaluation must be near or far.');
end
far=strcmp(evaluation,'far');
model=lower(char(option(source,'field_model','gaussian_nearfield_heras_csp')));
if any(strcmp(model,{'gaussian_farfield','farfield','gaussian_far'})), far=true; end
if far, model='gaussian_farfield'; else, model='gaussian_nearfield_heras_csp'; end
pol=lower(char(option(source,'polarization','linear_x')));
aliases=struct('horizontal','linear_x','horizontal_linear','linear_x', ...
    'vertical','linear_y','vertical_linear','linear_y', ...
    'right_hand_circular','rhcp','left_hand_circular','lhcp');
if isfield(aliases,pol), pol=aliases.(pol); end
polarization=find(strcmp(pol,{'linear_x','linear_y','rhcp','lhcp'}),1);
if isempty(polarization), error('gaussian_source:Polarization','Unsupported polarization.'); end
has_normal=any(isfield(target,{'normal_xyz','normal_xyz_precision_components','normal_xyz_mantissa_exponent'}));
current=logical(option(options,'calculate_current',has_normal));
if ~isscalar(current), error('gaussian_source:Options','Current switch must be scalar.'); end
end
function v=option(s,n,d), v=d; if isfield(s,n) && ~isempty(s.(n)), v=s.(n); end, end
