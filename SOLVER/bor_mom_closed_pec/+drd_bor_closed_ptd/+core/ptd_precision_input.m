function [data, meta] = ptd_precision_input(source, target, phys, options, precision)
%PTD_PRECISION_INPUT Validate and pack raw inputs, without physical arithmetic.
% Each row is [real limbs, imag limbs, real exponents, imag exponents].
% Every limb retains its own exponent, including MPFR tails below 2^-1074.
bits = option(options, 'precision_bits', 256);
if ~isnumeric(bits) || ~isscalar(bits) || ~isfinite(bits) || bits < 53 || bits ~= fix(bits)
    error('ptd_shore_yaghjian:PrecisionBits', 'precision_bits must be an integer >= 53.');
end
modes = {'fp64_compat','fp64_scaled','double_double','quad_double','mpfr'};
code = find(strcmp(precision, modes), 1);
if isempty(code), error('ptd_shore_yaghjian:PrecisionUnavailable','Unknown precision.'); end
counts = [1 1 2 4 ceil(bits/53)];
meta = struct('limbs', counts(code), 'code', code, 'bits', bits);
if code~=5,mode_bits=[53 53 106 212];meta.bits=mode_bits(code);end
names = {'xyz_m','inward_tangent_xyz','normal_xyz','edge_tangent_xyz', ...
    'direction_to_source_xyz','incident_E_Vpm','incident_H_Apm','dl_m'};
parts = cell(1, 8);
for j = 1:8
    aliases = {};
    if j == 6, aliases = {'incident_E','E'}; end
    if j == 7, aliases = {'incident_H','H'}; end
    parts{j} = read_value(source, names{j}, aliases);
end
n = size(parts{1}.r, 1);
if n < 1, error('ptd_shore_yaghjian:Source', 'Source must be nonempty.'); end
% The historical numeric dl_m API accepts either vector orientation.
if size(parts{8}.r,1)*size(parts{8}.r,2)==n
    weight=parts{8};l=size(weight.r,3);
    weight.r=reshape(weight.r,[n,1,l]);weight.i=reshape(weight.i,[n,1,l]);
    weight.er=reshape(weight.er,[n,1,l]);weight.ei=reshape(weight.ei,[n,1,l]);parts{8}=weight;
end
for j = 1:8
    columns = 3; if j == 8, columns = 1; end
    validate_shape(parts{j}, n, columns, names{j}, j~=6 && j~=7);
end
groups = option(source, 'group_id', ones(n,1));
if ~isnumeric(groups) || numel(groups)~=n || any(~isfinite(groups(:)))
    error('ptd_shore_yaghjian:Source','group_id must contain one finite ID per source.');
end
% Preserve the historical first-group contribution convention.
overrides=option(options,'settings',struct());
if ~isstruct(overrides),error('ptd_shore_yaghjian:Settings','Settings must be a struct.');end
defaults=drd_bor_closed_ptd.core.ptd_shore_yaghjian_settings();validated=overrides;
regularization={'minimum_sin_beta','eec_denominator_floor'};
for j=1:numel(regularization)
    key=regularization{j};
    if isfield(validated,key)&&isstruct(validated.(key)),validated.(key)=defaults.(key);end
end
settings=drd_bor_closed_ptd.core.ptd_shore_yaghjian_settings(validated);
for j=1:numel(regularization)
    key=regularization{j};
    if isfield(overrides,key),settings.(key)=overrides.(key);end
end
group_scale = 'shore_contribution_scale';
group_names = option(source,'group_name',{});
if iscell(group_names) && ~isempty(group_names)
    if strncmpi(group_names{1},'Sub',3), group_scale='shore_sub_contribution_scale';
    elseif strncmpi(group_names{1},'Main',4), group_scale='shore_main_contribution_scale';
    end
end
meta.mode = lower(char(option(options,'mode','near')));
if strcmp(meta.mode,'near'), t = read_value(target,'xyz_m',{});
elseif strcmp(meta.mode,'far'), t = read_value(target,'direction_xyz',{});
else, error('ptd_shore_yaghjian:Mode','Mode must be near or far.'); end
nt = size(t.r,1); validate_shape(t,nt,3,'target',true);
meta.ns = n; meta.nt = nt;
scalars = {read_value(phys,'k',{}), read_value(phys,'eta_0_imp',{}), ...
    read_value_default(target,'observation_radius_m',1), ...
    read_value(settings,'eec_denominator_floor',{}), ...
    read_value(settings,'minimum_sin_beta',{}), ...
    read_value(settings,'shore_contribution_scale',{})};
if strcmp(group_scale,'shore_contribution_scale')
    scalars{7}=numeric_payload(1);
else
    scalars{7}=read_value(settings,group_scale,{});
end
for j=1:numel(scalars), validate_shape(scalars{j},1,1,'physical scalar',true); end
all_parts = [parts,{t},scalars];
input_limbs = max(cellfun(@(p)size(p.r,3),all_parts));
% Keep every supplied limb in the wire representation. Rounding happens only
% when the chosen arithmetic imports a value, never in host preparation.
meta.input_limbs = input_limbs;
data = zeros(22*n+3*nt+7, 4*input_limbs);
row=1;
for j=1:numel(all_parts)
    p=all_parts{j}; count=size(p.r,1)*size(p.r,2); l=size(p.r,3);
    data(row:row+count-1,1:l)=reshape(p.r,count,l);
    data(row:row+count-1,input_limbs+(1:l))=reshape(p.i,count,l);
    data(row:row+count-1,2*input_limbs+(1:l))=reshape(p.er,count,l);
    data(row:row+count-1,3*input_limbs+(1:l))=reshape(p.ei,count,l);
    row=row+count;
end
meta.flags = [strcmp(meta.mode,'far'), ...
    strcmp(settings.shore_alpha_branch,'project_convention'), ...
    settings.shore_far_source_phase_sign,settings.shore_te_phi_sign, ...
    settings.shore_te_theta_sign,settings.shore_frame_x_sign, ...
    settings.shore_frame_y_sign,strcmp(settings.shore_incident_vector,'propagation'), ...
    strcmp(settings.shore_phasor_mapping,'public_edge'), ...
    settings.shore_tm_sign, settings.shore_te_sign];
meta.target_payload = t;
meta.radius_payload = scalars{3};
end

function p=read_value_default(s,name,fallback)
if ~isfield(s,name),s.(name)=fallback;end
p=read_value(s,name,{});
end

function p=read_value(s,name,aliases)
if ~isstruct(s), error('ptd_shore_yaghjian:Input','Inputs must be structs.'); end
bases=[{name},aliases]; value=[];
for j=1:numel(bases)
    key=[bases{j} '_precision_components'];
    if isfield(s,key),value=s.(key);break;end
end
if isempty(value)
    for j=1:numel(bases)
        key=[bases{j} '_mantissa_exponent'];
        if isfield(s,key),value=s.(key);break;end
    end
end
if isempty(value)
    if ~isfield(s,name),error('ptd_shore_yaghjian:Input','Missing %s.',name);end
    value=s.(name);
end
if isnumeric(value)
    p=numeric_payload(value);
elseif isstruct(value) && isfield(value,'real_components')
    r=value.real_components;
    i=option(value,'imag_components',zeros(size(r)));
    l=option(value,'component_count',size(r,3));
    if ~isnumeric(r)||~isreal(r)||~isnumeric(i)||~isreal(i)|| ...
            ~isequal(size(r),size(i))||ndims(r)>3||~isscalar(l)||l~=size(r,3)
        error('ptd_shore_yaghjian:Payload','Invalid precision components for %s.',name);
    end
    shape=[size(r,1),size(r,2)];
    p=struct('r',double(r),'i',double(i),'er', ...
        exponent(option(value,'real_exponent2',0),shape,l), ...
        'ei',exponent(option(value,'imag_exponent2',0),shape,l));
elseif isstruct(value)&&all(isfield(value,{'mantissa','exponent2'}))
    p=numeric_payload(value.mantissa);
    p.er=exponent(value.exponent2,size(p.er),1); p.ei=p.er;
else
    error('ptd_shore_yaghjian:Payload','Unrecognized precision payload for %s.',name);
end
if any(~isfinite(p.r(:)))||any(~isfinite(p.i(:)))
    error('ptd_shore_yaghjian:Payload','Components must be finite (%s).',name);
end
end

function p=numeric_payload(v)
if ~isnumeric(v)||ndims(v)>2,error('ptd_shore_yaghjian:Payload','Expected a numeric matrix.');end
p=struct('r',real(double(v)),'i',imag(double(v)), ...
    'er',zeros(size(v)),'ei',zeros(size(v)));
end

function e=exponent(e,shape,limbs)
if ~isnumeric(e)||~isreal(e),error('ptd_shore_yaghjian:Payload','Invalid exponent.');end
e=double(e);
if isscalar(e),e=repmat(e,[shape,limbs]);
elseif isequal(size(e),shape),e=repmat(e,[1,1,limbs]);end
if size(e,1)~=shape(1)||size(e,2)~=shape(2)||size(e,3)~=limbs||ndims(e)>3|| ...
        any(~isfinite(e(:)))||any(e(:)~=fix(e(:)))||any(abs(e(:))>2^30)
    error('ptd_shore_yaghjian:Payload','Exponents must be integral and within +/-2^30.');
end
end

function validate_shape(p,n,c,name,real_only)
if size(p.r,1)~=n||size(p.r,2)~=c||(real_only&&any(p.i(:)~=0))
    error('ptd_shore_yaghjian:InputShape','Invalid shape or complex geometry: %s.',name);
end
end

function v=option(s,n,f)
v=f;if isstruct(s)&&isfield(s,n)&&~isempty(s.(n)),v=s.(n);end
end
