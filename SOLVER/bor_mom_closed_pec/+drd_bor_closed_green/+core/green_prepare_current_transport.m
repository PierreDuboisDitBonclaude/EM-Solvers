function source = green_prepare_current_transport(source, precision)
%GREEN_PREPARE_CURRENT_TRANSPORT Promote limbs and apply exact binary shifts.
if strcmp(precision, 'fp64_scaled')
    if isfield(source,'J_precision_components') && ~isempty(source.J_precision_components)
        p=source.J_precision_components;
        shape=size(source.J_Apm);
        if ~isstruct(p) || ~all(isfield(p,{'real_components','imag_components','component_count'})) || ...
                p.component_count~=1 || ~isequal(size(p.real_components),shape) || ...
                ~isequal(size(p.imag_components),shape)
            error('green_surface_transfer:SourcePrecision','Scaled input requires one limb per component.');
        end
        r=p.real_components; i=p.imag_components;
        re=zeros(shape); ie=zeros(shape);
        if isfield(p,'real_exponent2'), re=double(p.real_exponent2); end
        if isfield(p,'imag_exponent2'), ie=double(p.imag_exponent2); end
        if ~isequal(size(re),shape) || ~isequal(size(ie),shape) || ...
                any(~isfinite([r(:);i(:);re(:);ie(:)])) || ...
                any([re(:);ie(:)]~=fix([re(:);ie(:)]))
            error('green_surface_transfer:SourcePrecision','Invalid scaled components or exponents.');
        end
        ex=max(re,ie); ex(i==0)=re(i==0); ex(r==0)=ie(r==0);
        rr=pow2(r,re-ex); ii=pow2(i,ie-ex);
        if any(pow2(rr(:),ex(:)-re(:))~=r(:)) || any(pow2(ii(:),ex(:)-ie(:))~=i(:))
            error('green_surface_transfer:PrecisionRange', ...
                'A common scaled complex exponent would discard an input component.');
        end
        source.J_mantissa_exponent=struct('mantissa',complex(rr,ii),'exponent2',ex);
    end
    if isfield(source,'J_mantissa_exponent') && ~isempty(source.J_mantissa_exponent)
        source.J_Apm=complex(zeros(size(source.J_Apm)));
    end
    return;
end
if strcmp(precision, 'mpfr')
    if ~isempty(drd_bor_closed_green.core.green_current_payload(source))
        source.J_Apm = complex(zeros(size(source.J_Apm)));
    end
    return;
end
if ~any(strcmp(precision, {'double_double', 'quad_double'})), return; end
payload = drd_bor_closed_green.core.green_current_payload(source);
if isempty(payload), return; end
limbs = 2;
if strcmp(precision, 'quad_double'), limbs = 4; end
shape = size(source.J_Apm);
required = {'real_components','imag_components','component_count'};
if ~isstruct(payload) || ~all(isfield(payload,required)) || ...
        ~isscalar(payload.component_count) || payload.component_count < 1 || ...
        payload.component_count > limbs || payload.component_count ~= fix(payload.component_count) || ...
        numel(payload.real_components) ~= prod(shape)*payload.component_count || ...
        numel(payload.imag_components) ~= prod(shape)*payload.component_count
    error('green_surface_transfer:SourcePrecision', 'Current payload does not fit selected precision.');
end
for side = {'real','imag'}
    name = [side{1} '_components'];
    exponent_name = [side{1} '_exponent2'];
    values = reshape(payload.(name), [shape,payload.component_count]);
    if ~isreal(values) || any(~isfinite(values(:)))
        error('green_surface_transfer:SourcePrecision', 'Current limbs must be finite real values.');
    end
    if isfield(payload, exponent_name)
        ex = double(payload.(exponent_name));
        if ~isequal(size(ex),shape) || any(~isfinite(ex(:))) || any(ex(:)~=fix(ex(:)))
            error('green_surface_transfer:SourcePrecision', 'Invalid current exponent.');
        end
        for limb = 1:payload.component_count
            original = values(:,:,limb);
            shifted = pow2(original,ex);
            if any(~isfinite(shifted(:))) || any(original(:)~=0 & shifted(:)==0) || ...
                    any(pow2(shifted(:),-ex(:))~=original(:))
                error('green_surface_transfer:PrecisionRange', ...
                    'Unscaled DD/QD cannot apply this exponent without losing a limb.');
            end
            values(:,:,limb) = shifted;
        end
    end
    promoted = zeros([shape,limbs]);
    promoted(:,:,1:payload.component_count) = values;
    payload.(name) = promoted;
    payload.(exponent_name) = zeros(shape);
end
payload.component_count = limbs;
source.J_precision_components = payload;
% The payload is authoritative, including when its double view overflowed.
source.J_Apm = complex(zeros(shape));
end
