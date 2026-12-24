function [field, local_model, info] = local_spherical_transfer_fp64_scaled(source, target, phys, options)
%LOCAL_SPHERICAL_TRANSFER Regular local spherical expansion inside source rings.
%   SOURCE requires xyz_m, J_Apm, dS_m2 and ring_id.
%   OPTIONS.expansion requires center_xyz_m and order_N.

    if nargin < 4 || isempty(options), options = struct(); end
    validate_phys(phys);
    validate_source(source);
    if ~isstruct(target) || ~isfield(target, 'xyz_m')
        error('local_spherical_transfer:Target', 'target.xyz_m is required.');
    end
    expansion = option(options, 'expansion', struct());
    if ~isstruct(expansion) || ~all(isfield(expansion, {'center_xyz_m', 'order_N'}))
        error('local_spherical_transfer:Expansion', ...
            'options.expansion requires center_xyz_m and order_N.');
    end
    algorithm = text_option(options, 'algorithm', 'regular_local_standard');
    backend = text_option(options, 'backend', 'mcode_serial');
    started = tic;
    if isfield(options, 'backend_function') && ~isempty(options.backend_function)
        [field, local_model, backend_info] = ...
            options.backend_function(source, target, phys, options);
    elseif strcmp(algorithm, 'regular_local_standard') && strcmp(backend, 'mcode_serial')
        [field, local_model, backend_info] = drd_local.core.local_spherical_transfer_expansion_core( ...
            source, target, phys, options, 'fp64_scaled');
    else
        error('local_spherical_transfer:BackendUnavailable', ...
            'This algorithm/backend requires options.backend_function.');
    end
    if option(options,'return_scaled_output',false)
        local_model.scaled_output=struct('format','BASE2_SCALED_COMPLEX_FP64', ...
            'Q1',scaled_view(drd_local.core.local_current_transport('field',local_model.Q_precision.Q1)), ...
            'Q2',scaled_view(drd_local.core.local_current_transport('field',local_model.Q_precision.Q2)), ...
            'E_internal',scaled_view(field.E_precision_components), ...
            'H_internal',scaled_view(field.H_precision_components));
        % The historical internal convention is the conjugate of public fields.
        local_model.scaled_output.E_internal.mantissa=conj(local_model.scaled_output.E_internal.mantissa);
        local_model.scaled_output.H_internal.mantissa=conj(local_model.scaled_output.H_internal.mantissa);
    end
    info = struct('algorithm', algorithm, 'backend', backend, ...
        'precision', 'fp64_scaled', 'elapsed_seconds', toc(started), ...
        'backend_info', backend_info);
end

function value=scaled_view(p)
% Legacy common-exponent view; authoritative separate-exponent payload stays intact.
r=p.real_components; i=p.imag_components;
er=double(p.real_exponent2)+zeros(size(r)); ei=double(p.imag_exponent2)+zeros(size(i));
er(r==0)=-Inf; ei(i==0)=-Inf;
e=max(er,ei); e(~isfinite(e))=0;
mr=pow2(r,er-e); mi=pow2(i,ei-e); mr(r==0)=0; mi(i==0)=0;
mantissa=complex(mr,mi); [~,shift]=log2(abs(mantissa));
value=struct('mantissa',complex(pow2(mr,-shift),pow2(mi,-shift)), ...
    'exponent2',e+shift);
end

function validate_source(source)
    required = {'xyz_m', 'J_Apm', 'dS_m2', 'ring_id'};
    if ~isstruct(source) || ~all(isfield(source, required))
        error('local_spherical_transfer:Source', 'Source fields are incomplete.');
    end
    n = size(source.xyz_m, 1);
    if size(source.xyz_m, 2) ~= 3 || ~isequal(size(source.J_Apm), [n, 3]) || ...
            numel(source.dS_m2) ~= n || numel(source.ring_id) ~= n
        error('local_spherical_transfer:Source', 'Source arrays are inconsistent.');
    end
end

function validate_phys(phys)
    if ~isstruct(phys) || ~all(isfield(phys, {'k', 'eta_0_imp'}))
        error('local_spherical_transfer:Phys', 'phys requires k and eta_0_imp.');
    end
end

function value = text_option(options, name, fallback)
    value = lower(strtrim(char(option(options, name, fallback))));
end

function value = option(options, name, fallback)
    value = fallback;
    if isstruct(options) && isfield(options, name) && ~isempty(options.(name))
        value = options.(name);
    end
end
