% Modified for standalone distribution: format-specific readers excluded.
function [models, report] = imported_swe_fp64_compat(file_path, phys, options)
%IMPORTED_SWE Import external field data into canonical Hansen SWE models.
%
% [MODELS, REPORT] = IMPORTED_SWE(FILE_PATH, PHYS, OPTIONS)
%
% Supported inputs:
%   MAT with Q, drd_feed_models or drd_feed_field
%
% Sampled finite-sphere and far-field MAT data accept exact Gauss-Legendre
% or Clenshaw-Curtis theta quadrature and complete uniform phi sampling.
% Display-only dBi files are rejected because amplitude without complex
% phase is not a physical SWE.

if nargin < 3 || isempty(options)
    options = struct();
end
precise = isfield(options,'precision_backend_function');
if precise
    L = drd_import.core.imported_swe_field_payload('layout',options);
    phys = drd_import.core.imported_swe_real_input('normalize',phys, ...
        {'f','k','mu_0','eps_0','eta_0_imp','eta_0_admit','lambda','c'},L);
    phys.precision_original_f = drd_import.core.imported_swe_real_input('get',phys,'f');
    options = drd_import.core.imported_swe_real_input('normalize',options, ...
        {'frequency_hz','sphere_radius_m','minimum_valid_radius_m'},L);
end
validate_phys(phys);
options = complete_options(options);
if isstruct(file_path)
    [models,warnings] = import_entries(file_path,phys,options,'in_memory');
    report = struct('source_file','','source_type','in_memory_fields', ...
        'model_count',numel(models),'warnings',{warnings}, ...
        'time_convention_target','exp(-j*omega*t) / h_n^(1)');
    return;
end
if isstring(file_path)
    file_path = char(file_path);
end
if ~ischar(file_path) || drd_import.native('exists', 'backends/mcode/fp64_compat/imported_swe_fp64_compat.m', file_path, 'file') ~= 2
    error('imported_swe:File', 'The imported field file does not exist.');
end
[~, stem, extension] = fileparts(file_path);
extension = lower(extension);

if strcmp(extension, '.mat')
    [models, warnings] = import_mat(file_path, phys, options, stem);
    source_type = 'sampled sphere / Hansen MAT';
else
    error('imported_swe:Extension', ...
        'Unsupported imported-field extension: %s.', extension);
end
for index = 1:numel(models)
    models(index).source_file = file_path;
end
report = struct( ...
    'source_file', [stem, extension], ...
    'source_type', source_type, ...
    'model_count', numel(models), ...
    'warnings', {warnings}, ...
    'time_convention_target', 'exp(-j*omega*t) / h_n^(1)');
end

function options = complete_options(options)
analysis_backend_was_supplied = isfield(options, 'analysis_backend') && ...
    ~isempty(options.analysis_backend);
defaults = struct( ...
    'time_convention', 'auto', ...
    'polarization', 'embedded', ...
    'frequency_hz', [], ...
    'sphere_radius_m', [], ...
    'minimum_valid_radius_m', [], ...
    'field_domain', '', ...
    'farfield_normalization', 'auto', ...
    'theta_sampling', 'auto', ...
    'phi_sampling', 'auto', ...
    'cut_mode', 'auto', ...
    'analysis_backend', 'auto', ...
    'N', [], ...
    'pole_relative_tolerance', 1e-8, ...
    'nyquist_relative_tolerance', 1e-8, ...
    'name', '');
names = fieldnames(defaults);
for index = 1:numel(names)
    if ~isfield(options, names{index}) || isempty(options.(names{index}))
        options.(names{index}) = defaults.(names{index});
    end
end
if ~analysis_backend_was_supplied && isfield(options, 'backend') && ...
        ~isempty(options.backend)
    options.analysis_backend = options.backend;
end
options.theta_sampling = canonical_choice(options.theta_sampling, ...
    {'auto', 'gauss_legendre', 'clenshaw_curtis'}, ...
    {'gl', 'gauss', 'cc', 'clenshaw', 'equidistant_theta'}, ...
    {'gauss_legendre', 'gauss_legendre', 'clenshaw_curtis', ...
     'clenshaw_curtis', 'clenshaw_curtis'}, 'theta_sampling');
options.phi_sampling = canonical_choice(options.phi_sampling, ...
    {'auto', 'full_uniform'}, {'uniform_full_sphere'}, {'full_uniform'}, ...
    'phi_sampling');
options.cut_mode = canonical_choice(options.cut_mode, ...
    {'auto', 'rotational_symmetry', 'full_sphere'}, ...
    {'rotational', 'single_cut', 'complete'}, ...
    {'rotational_symmetry', 'rotational_symmetry', 'full_sphere'}, ...
    'cut_mode');
options.analysis_backend = canonical_choice(options.analysis_backend, ...
    {'auto', 'serial_mcode', 'native_cpu', 'cuda_fp64', ...
     'host_parallel', 'matlab_parallel', 'octave_parallel'}, ...
    {'serial', 'mcode', 'openmp', 'cuda', 'parallel_cpu'}, ...
    {'serial_mcode', 'serial_mcode', 'native_cpu', 'cuda_fp64', ...
     'host_parallel'}, 'analysis_backend');
if ~isempty(options.N) && (~isscalar(options.N) || ~isfinite(options.N) || ...
        options.N < 1 || options.N ~= round(options.N))
    error('imported_swe:Options', 'options.N must be a positive integer.');
end
validate_nonnegative_scalar(options.pole_relative_tolerance, ...
    'pole_relative_tolerance');
validate_nonnegative_scalar(options.nyquist_relative_tolerance, ...
    'nyquist_relative_tolerance');
end

function [models, warnings] = import_mat(file_path, phys, options, stem)
loaded = load(file_path);
if isfield(loaded, 'drd_feed_models')
    entries = loaded.drd_feed_models;
elseif isfield(loaded, 'drd_feed_field')
    entries = loaded.drd_feed_field;
elseif isfield(loaded, 'Q') || isfield(loaded,'Q_prime')
    entries=struct();
    if isfield(loaded,'Q'),entries.Q=loaded.Q;end
    if isfield(loaded,'Q_prime'),entries.Q_prime=loaded.Q_prime;end
    copy_names = {'frequency_hz', 'minimum_valid_radius_m', ...
        'polarization', 'name', 'time_convention', 'coefficient_time_convention', 'Q_precision', 'plan', ...
        'frame_precision','rotation_local_to_global','translation_xyz_m', ...
        'center_xyz_m','center_local_xyz_m','actual_source_radius_m', ...
        'minimum_sphere_radius_precision_components'};
    base_names = copy_names;
    for k=1:numel(base_names)
        copy_names{end+1} = [base_names{k} '_precision_components'];
        copy_names{end+1} = [base_names{k} '_mantissa_exponent'];
    end;
    for index = 1:numel(copy_names)
        if isfield(loaded, copy_names{index})
            entries.(copy_names{index}) = loaded.(copy_names{index});
        end
    end
else
    error('imported_swe:MAT', ...
        ['MAT input must contain drd_feed_models, drd_feed_field ', ...
         'or a Q or Q_prime array.']);
end
[models,warnings] = import_entries(entries,phys,options,stem);
end

function [models,warnings] = import_entries(entries,phys,options,stem)
if ~isstruct(entries)
    error('imported_swe:MAT', 'Imported MAT entries must be structs.');
end

models = struct([]);
warnings = {};
for index = 1:numel(entries)
    entry = entries(index);
    if isfield(options,'precision_backend_function')
        entry = drd_import.core.imported_swe_real_input('normalize',entry, ...
            {'frequency_hz','radius_m','minimum_valid_radius_m'}, ...
            drd_import.core.imported_swe_field_payload('layout',options));
    end
    if isfield(entry,'Q') || isfield(entry,'Q_prime')
        model = direct_hansen_model(entry, phys, options, stem, index);
        entry_warnings = {};
    else
        [model, entry_warnings] = sampled_field_model( ...
            entry, phys, options, stem, index);
    end
    if isfield(options,'precision_backend_function')
        model = retain_input_metadata(model,entry,options);
    end
    if isfield(options,'precision_backend_function')
        for key={'rotation_local_to_global','translation_xyz_m','center_xyz_m', ...
                'center_local_xyz_m','actual_source_radius_m','minimum_valid_radius_m'}
            name=key{1};
            if isfield(model,name) && isstruct(model.(name))
                retained=model.(name);
                model.(name)=drd_import.core.imported_swe_real_input('visible',retained);
                if ~isfield(model,[name '_precision_components'])
                    model.([name '_precision_components'])=retained;
                end
            end
        end
    end
    models = append_struct(models, model);
    warnings = [warnings, entry_warnings]; %#ok<AGROW>
end
end

function model = direct_hansen_model(entry, phys, options, stem, index)
if isfield(entry,'Q_prime')
    assert(~isfield(entry,'Q')&&~isfield(entry,'Q_precision'), ...
        'imported_swe:HansenQ','Provide Q_prime alone, not alongside Q or a Q precision payload.');
    Q=qprime_to_hansen(entry.Q_prime);
else
    Q = complex(double(entry.Q));
end
if isempty(Q) || ndims(Q) > 3 || size(Q, 1) ~= 2
    error('imported_swe:HansenQ', ...
        'Hansen Q must have size 2-by-(2N+1)-by-N.');
end
N = size(Q, 3);
if size(Q, 2) ~= 2*N + 1 || ...
        (~isfield(entry,'Q_precision') && ...
        (any(~isfinite(real(Q(:)))) || any(~isfinite(imag(Q(:))))))
    error('imported_swe:HansenQ', ...
        'Hansen Q dimensions or values are invalid.');
end
% The time sign of the coefficient basis is distinct from the public field.
declared=metadata_text(entry,'coefficient_time_convention','');
fallback=metadata_text(entry,'time_convention','');
if isempty(declared)
    declared=fallback;
elseif ~isempty(fallback)&&~strcmp(canonical_time_convention(declared),canonical_time_convention(fallback))
    error('imported_swe:TimeConvention','Conflicting coefficient time conventions. Use public_time_convention for fields.');
end
if ~strcmpi(options.time_convention,'auto')
    requested=canonical_time_convention(options.time_convention);
    if ~isempty(declared)&&~strcmp(canonical_time_convention(declared),requested)
        error('imported_swe:TimeConvention','Conflicting coefficient time conventions.');
    end
    declared=requested;
end
if isempty(declared),declared='exp(-j*omega*t)';end
declared=canonical_time_convention(declared);
conversion='none; coefficients already canonical Hansen';
if isfield(entry,'Q_prime')
    assert(strcmp(declared,'exp(-j*omega*t)'),'imported_swe:TimeConvention', ...
        'Q_prime is defined in the negative-time basis.');
    conversion='Q_Hansen = sqrt(8*pi) * Q_prime';
elseif strcmp(declared,'exp(+j*omega*t)')
    assert(~isfield(entry,'Q_precision'),'imported_swe:PrecisionPayload', ...
        'Saved Q precision payloads require canonical negative-time coefficients.');
    Q=conj(Q);
    conversion='conjugated positive-time power-normalized Q to Hansen';
end
[frequency_hz, frequency_payload] = numeric_metadata( ...
    entry, options, 'frequency_hz', 'frequency_hz', frequency_fallback(phys));
model_phys = physics_at_frequency(phys, frequency_hz, frequency_payload);
minimum_radius = optional_numeric_metadata( ...
    entry, options, 'minimum_valid_radius_m', 0);
model = base_model(model_name(entry, options, stem, index), ...
    model_phys, N, Q, minimum_radius, ...
    polarization_metadata(entry, options), 'hansen_coefficients_mat');
model.source_time_convention=declared;
model.time_conversion=conversion;
if isfield(entry,'Q_precision')
    p = entry.Q_precision;
    if ~isstruct(p) || ~isscalar(p) || ~all(isfield(p, ...
            {'format_id','precision','component_count','order_N','m_values','Q1','Q2'})) || ...
            ~strcmp(p.format_id,'drd_hansen_q_binary_limb_v1') || p.order_N ~= N
        error('imported_swe:PrecisionPayload','Invalid saved Hansen Q payload.');
    end
    model.Q_precision = p;
end
for key = {'plan','rotation_local_to_global','translation_xyz_m','center_xyz_m', ...
        'center_local_xyz_m','minimum_valid_radius_m','actual_source_radius_m', ...
        'frame_precision','minimum_sphere_radius_precision_components','phys_precision'}
    if isfield(entry,key{1}), model.(key{1}) = entry.(key{1}); end
    for suffix = {'_precision_components','_mantissa_exponent'}
        name = [key{1} suffix{1}];
        if isfield(entry,name), model.(name) = entry.(name); end
    end
end
end

function Q=qprime_to_hansen(raw)
% Q_prime already uses the internal negative-time basis. The field
% evaluator conjugates the synthesized fields once for +jwt output.
assert(isnumeric(raw)&&~issparse(raw),'imported_swe:HansenQ','Expected numeric Q_prime.');
Q=sqrt(8*pi).*double(raw);
end

function model = retain_input_metadata(model,entry,options)
for key = {'frame_precision','rotation_local_to_global','translation_xyz_m', ...
        'center_xyz_m','center_local_xyz_m','actual_source_radius_m', ...
        'minimum_sphere_radius_precision_components'}
    name = key{1};
    if isfield(entry,name), model.(name) = entry.(name); end
    for suffix = {'_precision_components','_mantissa_exponent'}
        full = [name suffix{1}];
        if isfield(entry,full), model.(full) = entry.(full); end
    end
end
minimum_source=entry;
p = drd_import.core.imported_swe_real_input('get',entry,'minimum_valid_radius_m');
if isempty(p)
    minimum_source=options;
    p=drd_import.core.imported_swe_real_input('get',options,'minimum_valid_radius_m');
end
if ~isempty(p) && drd_import.core.imported_swe_real_input('has_payload',minimum_source,'minimum_valid_radius_m')
    model.minimum_valid_radius_m_precision_components = p;
    if ~isfield(entry,'minimum_sphere_radius_precision_components')
        model.minimum_sphere_radius_precision_components = p;
    end
end
p = drd_import.core.imported_swe_real_input('get',entry,'radius_m');
if ~isempty(p)
    model.source_sphere_radius_m_precision_components = p;
    model.actual_source_radius_m_precision_components = p;
end
end

function [model, warnings] = sampled_field_model( ...
        entry, phys, options, stem, index)
domain = resolve_field_domain(entry, options);
if strcmp(domain, 'farfield')
    [model, warnings] = sampled_farfield_model( ...
        entry, phys, options, stem, index);
else
    [model, warnings] = sampled_sphere_model( ...
        entry, phys, options, stem, index);
end
end

function [model, warnings] = sampled_sphere_model( ...
        entry, phys, options, stem, index)
warnings = {};
field = attach_sampling_metadata(entry_field(entry), entry, options);
[frequency_hz, frequency_payload] = numeric_metadata( ...
    entry, options, 'frequency_hz', 'frequency_hz', frequency_fallback(phys));
model_phys = physics_at_frequency(phys, frequency_hz, frequency_payload);
[radius_m, radius_payload] = numeric_metadata( ...
    entry, options, 'radius_m', 'sphere_radius_m', []);
if ~isempty(radius_payload), model_phys.precision_radius = radius_payload; end
N = requested_sample_order(entry, field, options);
[time_convention, inference, time_warning] = ...
    resolve_time_convention(entry, options, frequency_hz);
if ~isempty(time_warning)
    warnings{end + 1} = time_warning;
end
if strcmp(time_convention, 'exp(+j*omega*t)')
    field = conjugate_components(field, ...
        {'E_r', 'E_theta', 'E_phi', 'H_r', 'H_theta', 'H_phi'});
    conversion = 'conjugated complete E/H field to SWE exp(-j*omega*t)';
else
    conversion = 'none; sampled E/H already use SWE exp(-j*omega*t)';
end
[Q, analysis_info] = drd_import.core.imported_swe_analysis_core( ...
    field, N, radius_m, model_phys, 'nearfield', options);
N = analysis_info.N;
minimum_radius = optional_numeric_metadata( ...
    entry, options, 'minimum_valid_radius_m', 0);
model = base_model(model_name(entry, options, stem, index), ...
    model_phys, N, Q, minimum_radius, ...
    polarization_metadata(entry, options), ...
    ['sampled_', analysis_info.theta_sampling, '_sphere']);
[model, analysis_info] = attach_precision_payload(model, analysis_info);
model.source_sphere_radius_m = radius_m;
model.actual_source_radius_m = radius_m;
if ~isempty(radius_payload)
    model.source_sphere_radius_m_precision_components=radius_payload;
    model.actual_source_radius_m_precision_components=radius_payload;
end
model.source_time_convention = time_convention;
model.time_convention_inference = inference;
model.time_conversion = conversion;
model.analysis = analysis_info;
model.source_field_domain = 'nearfield';
model.source_theta_sampling = analysis_info.theta_sampling;
model.source_phi_sampling = analysis_info.phi_sampling;
model.resolved_modes = analysis_info.resolved_modes;
end

function [model, warnings] = sampled_farfield_model( ...
        entry, phys, options, stem, index)
warnings = {};
field = attach_sampling_metadata(entry_field(entry), entry, options);
[frequency_hz, frequency_payload] = numeric_metadata( ...
    entry, options, 'frequency_hz', 'frequency_hz', frequency_fallback(phys));
model_phys = physics_at_frequency(phys, frequency_hz, frequency_payload);
N = requested_sample_order(entry, field, options);
[time_convention, inference, time_warning] = ...
    resolve_time_convention(entry, options, frequency_hz);
if ~isempty(time_warning)
    warnings{end + 1} = time_warning;
end
if strcmp(time_convention, 'exp(+j*omega*t)')
    field = conjugate_components(field, ...
        {'E_theta', 'E_phi', 'H_theta', 'H_phi'});
    conversion = 'conjugated complete far field to SWE exp(-j*omega*t)';
else
    conversion = 'none; far field already uses SWE exp(-j*omega*t)';
end
[field, normalization, reference_radius] = normalize_farfield( ...
    field, entry, options, model_phys);
[Q, analysis_info] = drd_import.core.imported_swe_analysis_core( ...
    field, N, Inf, model_phys, 'farfield', options);
N = analysis_info.N;
minimum_radius = optional_numeric_metadata( ...
    entry, options, 'minimum_valid_radius_m', 0);
model = base_model(model_name(entry, options, stem, index), ...
    model_phys, N, Q, minimum_radius, ...
    polarization_metadata(entry, options), ...
    ['sampled_', analysis_info.theta_sampling, '_farfield_pattern']);
[model, analysis_info] = attach_precision_payload(model, analysis_info);
model.source_field_domain = 'farfield';
model.source_farfield_normalization = normalization;
model.source_reference_radius_m = reference_radius;
if isfield(field,'precision_radius_normalization') && isstruct(field.precision_radius_normalization)
    model.source_reference_radius_m_precision_components=field.precision_radius_normalization;
end
model.source_time_convention = time_convention;
model.time_convention_inference = inference;
model.time_conversion = conversion;
model.analysis = analysis_info;
model.source_theta_sampling = analysis_info.theta_sampling;
model.source_phi_sampling = analysis_info.phi_sampling;
model.resolved_modes = analysis_info.resolved_modes;
end

function [field, normalization, radius_m] = normalize_farfield( ...
        field, entry, options, phys)
normalization = metadata_text(entry, 'farfield_normalization', '');
if isempty(normalization) || strcmpi(normalization, 'auto')
    normalization = options.farfield_normalization;
end
if isempty(normalization) || strcmpi(normalization, 'auto')
    normalization = 'hansen_pattern';
end
value = lower(strrep(strtrim(char(normalization)), ' ', '_'));
radius_m = [];
if any(strcmp(value, {'hansen_pattern', 'hansen_farfield_pattern', ...
        'sqrt4pi_kr_exp_minus_ikr'}))
    normalization = 'hansen_pattern';
    return;
end
if ~any(strcmp(value, {'field_at_reference_radius', ...
        'reference_radius_field', 'finite_radius_farfield'}))
    error('imported_swe:FarfieldNormalization', ...
        'Unknown far-field normalization: %s.', normalization);
end
[radius_m, radius_payload] = numeric_metadata( ...
    entry, options, 'radius_m', 'sphere_radius_m', []);
if isfield(options, 'precision_backend_function')
    field.precision_radius_normalization = radius_m;
    if ~isempty(radius_payload), field.precision_radius_normalization = radius_payload; end
    normalization = 'field_at_reference_radius_to_hansen_pattern';
    return;
end
scale = sqrt(4*pi)*phys.k*radius_m*exp(-1i*phys.k*radius_m);
field = scale_components(field, ...
    {'E_theta', 'E_phi', 'H_theta', 'H_phi'}, scale);
normalization = 'field_at_reference_radius_to_hansen_pattern';
end

function [convention, inference, warning_text] = ...
        resolve_time_convention(entry, options, frequency_hz)
warning_text = '';
requested = lower(strtrim(char(options.time_convention)));
embedded = metadata_text(entry, 'time_convention', '');
if strcmp(requested, 'auto') && ~isempty(embedded) && ...
        isempty(strfind(lower(embedded), 'unknown')) %#ok<STREMP>
    convention = canonical_time_convention(embedded);
    inference = struct( ...
        'confidence', 'metadata', ...
        'method', 'file metadata', ...
        'time_convention', convention);
    return;
end
if ~strcmp(requested, 'auto') && ...
        isempty(strfind(requested, 'unknown')) %#ok<STREMP>
    convention = canonical_time_convention(options.time_convention);
    inference = struct( ...
        'confidence', 'user', ...
        'method', 'explicit import selection', ...
        'time_convention', convention);
    return;
end
probe = entry;
probe.frequency_hz = frequency_hz;
inference = infer_time_convention(probe);
if isempty(inference.time_convention)
    convention = 'exp(+j*omega*t)';
    warning_text = ['Time convention could not be determined. ', ...
        'exp(+j*omega*t) was assumed; verify it before scientific use.'];
else
    convention = inference.time_convention;
    warning_text = sprintf( ...
        'Time convention inferred as %s with %s confidence.', ...
        convention, inference.confidence);
end
end

function result = infer_time_convention(sample)
result = struct( ...
    'time_convention', '', ...
    'confidence', 'indeterminate', ...
    'method', 'insufficient radial phase information', ...
    'residual_exp_positive_jwt', NaN, ...
    'residual_exp_negative_jwt', NaN);
required = {'radial_probe_r_m', 'radial_probe_value', 'frequency_hz'};
if ~all(isfield(sample, required))
    return;
end
radius = double(sample.radial_probe_r_m(:));
values = sample.radial_probe_value(:);
if numel(radius) < 3 || numel(values) ~= numel(radius) || ...
        any(~isfinite(radius)) || any(~isfinite(values)) || ...
        any(abs(values) == 0)
    return;
end
[radius, order] = sort(radius);
values = values(order);
k = 2*pi*double(sample.frequency_hz)/299792458;
delta_radius = diff(radius);
measured = values(2:end)./values(1:end - 1);
measured = measured./abs(measured);
expected_positive = exp(-1i*k*delta_radius);
expected_negative = exp(1i*k*delta_radius);
residual_positive = sqrt(mean(angle( ...
    measured./expected_positive).^2))/pi;
residual_negative = sqrt(mean(angle( ...
    measured./expected_negative).^2))/pi;
result.residual_exp_positive_jwt = residual_positive;
result.residual_exp_negative_jwt = residual_negative;
result.method = 'radial complex phase-ratio comparison';
if residual_positive < residual_negative
    result.time_convention = 'exp(+j*omega*t)';
    best = residual_positive;
    separation = residual_negative/max(residual_positive, eps);
else
    result.time_convention = 'exp(-j*omega*t)';
    best = residual_negative;
    separation = residual_positive/max(residual_negative, eps);
end
if best <= 0.02 && separation >= 4
    result.confidence = 'high';
elseif best <= 0.10 && separation >= 2
    result.confidence = 'limited';
else
    result.time_convention = '';
    result.confidence = 'indeterminate';
end
end

function model = base_model( ...
        name, phys, N, Q, minimum_radius, polarization, source_type)
plan = struct( ...
    'api_version', 1, ...
    'domain', 'imported_hansen_swe', ...
    'N', N, ...
    'M', [], ...
    'c', 3, ...
    'phys', phys, ...
    'center_xyz_m', [0, 0, 0], ...
    'minimum_sphere_radius_m', minimum_radius, ...
    'time_convention', 'exp(+iwt)', ...
    'coefficient_storage', 'dense');
model = struct( ...
    'format_id', 'drd_standalone_hansen_swe', ...
    'schema_version', 1, ...
    'name', char(name), ...
    'source_type', source_type, ...
    'frequency_hz', phys.f, ...
    'N', N, ...
    'plan', plan, ...
    'Q', complex(Q), ...
    'order_N', N, ...
    'm_values', -N:N, ...
    'center_xyz_m', [0, 0, 0], ...
    'center_local_xyz_m', [0, 0, 0], ...
    'minimum_valid_radius_m', minimum_radius, ...
    'actual_source_radius_m', minimum_radius, ...
    'rotation_local_to_global', eye(3), ...
    'translation_xyz_m', [0, 0, 0], ...
    'coefficient_storage', 'dense', ...
    'coefficient_time_convention', 'exp(-iwt)', ...
    'public_time_convention', 'exp(+j*omega*t)', ...
    'total_power_w', 0.5*sum(abs(Q(:)).^2), ...
    'polarization', polarization, ...
    'polarization_locked', true, ...
    'coordinate_system', 'feed_local_cartesian_z_boresight', ...
    'coefficient_convention', ...
        'power_normalized_hansen_Q_smn_c3_hankel1', ...
    'internal_time_convention', 'exp(-j*omega*t)', ...
    'source_field_domain', 'coefficients');
if isfield(phys,'precision_original_f')
    model.plan.phys_precision = phys;
    model.frequency_hz_precision_components = drd_import.core.imported_swe_real_input('get',phys,'f');
end
end

function [model, analysis_info] = attach_precision_payload( ...
        model, analysis_info)
if isfield(analysis_info,'execution') && isfield(analysis_info.execution,'phys_precision')
    model.plan.phys_precision=analysis_info.execution.phys_precision;
    for key=fieldnames(model.plan.phys_precision).'
        model.plan.phys.(key{1})=drd_import.core.imported_swe_real_input('visible',model.plan.phys_precision.(key{1}));
        model.plan.phys.([key{1} '_precision_components'])=model.plan.phys_precision.(key{1});
    end
end
if isstruct(analysis_info) && isfield(analysis_info, 'Q_precision') && ...
        ~isempty(analysis_info.Q_precision)
    model.Q_precision = analysis_info.Q_precision;
    analysis_info = rmfield(analysis_info, 'Q_precision');
end
end

function phys_out = physics_at_frequency(phys, frequency_hz, frequency_payload)
phys_out = phys;
if isfield(phys,'precision_original_f'),phys_out.precision_input_phys=phys;end
phys_out.f = double(frequency_hz);
phys_out.precision_physics = [double(frequency_hz), phys.c, phys.eps_0, phys.mu_0];
phys_out.lambda = phys.c/phys_out.f;
phys_out.k = 2*pi/phys_out.lambda;
phys_out.eta_0_admit = sqrt(phys.eps_0/phys.mu_0);
phys_out.eta_0_imp = 1/phys_out.eta_0_admit;
if isfield(phys,'precision_original_f')
    if nargin < 3 || isempty(frequency_payload)
        frequency_payload = phys.precision_original_f;
        if frequency_hz ~= phys.f, frequency_payload = frequency_hz; end
    end
    phys_out.f_precision_components = drd_import.core.imported_swe_real_input('canonical',frequency_payload);
end
end

function field = entry_field(entry)
if isfield(entry, 'field')
    field = entry.field;
else
    field = entry;
end
if ~isstruct(field) || ~isscalar(field)
    error('imported_swe:Field', 'Sampled field data must be a scalar struct.');
end
end

function field = attach_sampling_metadata(field, entry, options)
field = drd_import.core.imported_swe_field_payload('normalize', field);
names = {'theta_rad', 'theta_deg', 'phi_rad', 'phi_deg'};
for k=1:4
    names{end+1} = [names{k} '_precision_components'];
    names{end+1} = [names{k} '_mantissa_exponent'];
end
for index = 1:numel(names)
    name = names{index};
    if ~isfield(field, name) && isfield(entry, name) && ...
            ~isempty(entry.(name))
        field.(name) = entry.(name);
    end
end
if ~isfield(field, 'grid') && isfield(entry, 'grid') && ...
        isstruct(entry.grid)
    field.grid = entry.grid;
end
if isfield(options,'precision_backend_function')
    field = drd_import.core.imported_swe_real_input('normalize',field, ...
        {'theta_rad','theta_deg','phi_rad','phi_deg'},drd_import.core.imported_swe_field_payload('layout',options));
end
end

function field = conjugate_components(field, names)
if isfield(field,'precision_cut_basis')
    field.precision_cut_basis(:,1) = -field.precision_cut_basis(:,1);
end
if isfield(field,'precision_reconstruction')
    code = field.precision_reconstruction(1);
    if code == 2 || code == 3, field.precision_reconstruction(1) = 5-code; end
end
for index = 1:numel(names)
    if isfield(field, names{index})
        field.(names{index}) = conj(field.(names{index}));
        key = [names{index} '_precision_components'];
        if isfield(field, key)
            field.(key) = drd_import.core.imported_swe_field_payload('conjugate', field.(key));
        end
    end
end
end

function field = scale_components(field, names, scale)
for index = 1:numel(names)
    if isfield(field, names{index})
        field.(names{index}) = scale*field.(names{index});
    end
end
end

function convention = canonical_time_convention(value)
value = lower(strrep(strtrim(char(value)), ' ', ''));
token = strrep(strrep(strrep(value,'i','j'),'*',''),'omega','w');
if strcmp(value,'positive')||any(strcmp(token,{'exp(+jwt)','exp(jwt)','+jwt','+j'}))
    convention = 'exp(+j*omega*t)';
elseif strcmp(value,'negative')||any(strcmp(token,{'exp(-jwt)','-jwt','-j'}))
    convention = 'exp(-j*omega*t)';
else
    error('imported_swe:TimeConvention', ...
        'Unknown time convention: %s.', char(value));
end
end

function domain = resolve_field_domain(entry, options)
domain = metadata_text(entry, 'field_domain', '');
if isempty(domain)
    domain = metadata_text(entry, 'input_domain', '');
end
if isempty(domain)
    domain = options.field_domain;
end
value = lower(strrep(strtrim(char(domain)), ' ', ''));
if any(strcmp(value, {'nearfield', 'near_field', 'finitesphere'}))
    domain = 'nearfield';
elseif any(strcmp(value, {'farfield', 'far_field', ...
        'farfieldpattern', 'far-fieldpattern'}))
    domain = 'farfield';
else
    error('imported_swe:FieldDomain', ...
        'Specify nearfield or farfield for sampled input data.');
end
end

function N = requested_sample_order(entry, field, options)
if isfield(entry, 'N') && ~isempty(entry.N)
    N = round(double(entry.N));
elseif ~isempty(options.N)
    N = round(double(options.N));
elseif has_explicit_sampling(field)
    N = [];
elseif isfield(field, 'E_theta')
    N = size(field.E_theta, 2) - 1;
else
    error('imported_swe:SampleOrder', ...
        'Cannot determine the sampled-grid order N.');
end
if ~isempty(N) && (~isscalar(N) || ~isfinite(N) || N < 1)
    error('imported_swe:SampleOrder', 'Sample order N must be positive.');
end
end

function value = has_explicit_sampling(field)
value = isfield(field, 'theta_rad') || isfield(field, 'theta_deg') || ...
    isfield(field, 'phi_rad') || isfield(field, 'phi_deg') || ...
    (isfield(field, 'grid') && isstruct(field.grid) && ...
     (isfield(field.grid, 'theta') || isfield(field.grid, 'theta_rad')));
end

function value = frequency_fallback(phys)
value=phys.f;
if isfield(phys,'precision_original_f'),value=phys.precision_original_f;end
end

function [value, payload] = numeric_metadata( ...
        entry, options, entry_name, option_name, fallback)
payload = [];
if isfield(options,'precision_backend_function')
    payload = drd_import.core.imported_swe_real_input('get',entry,entry_name);
    if isempty(payload), payload = drd_import.core.imported_swe_real_input('get',options,entry_name); end
    if isempty(payload), payload = drd_import.core.imported_swe_real_input('get',options,option_name); end
    if isempty(payload) && ~isempty(fallback), payload=drd_import.core.imported_swe_real_input('canonical',fallback); end
    if ~isempty(payload)
        value = drd_import.core.imported_swe_real_input('visible',payload);
        if ~isscalar(value) || value<0 || ~any(payload.real_components(:))
            error('imported_swe:Metadata','%s must be positive.',option_name);
        end
        return;
    end
end
value = optional_numeric_metadata(entry, options, entry_name, fallback);
if isempty(value) && isfield(options, option_name)
    value = options.(option_name);
end
if isempty(value) || ~isscalar(value) || ~isfinite(value) || value <= 0
    error('imported_swe:Metadata', ...
        '%s is required and must be positive.', option_name);
end
value = double(value);
end

function value = optional_numeric_metadata( ...
        entry, options, name, fallback)
value = fallback;
if isfield(options,'precision_backend_function')
    p = drd_import.core.imported_swe_real_input('get',entry,name);
    if isempty(p), p = drd_import.core.imported_swe_real_input('get',options,name); end
    if ~isempty(p), value = drd_import.core.imported_swe_real_input('visible',p); end
    if ~isempty(value) && (~isscalar(value) || ~isfinite(value) || value<0)
        error('imported_swe:Metadata','%s must be finite and nonnegative.',name);
    end
    return;
end
if isfield(entry, name) && ~isempty(entry.(name))
    value = entry.(name);
elseif isfield(options, name) && ~isempty(options.(name))
    value = options.(name);
end
if ~isempty(value)
    if ~isscalar(value) || ~isfinite(value) || value < 0
        error('imported_swe:Metadata', ...
            '%s must be finite and nonnegative.', name);
    end
    value = double(value);
end
end

function [frequency,payload] = required_frequency(options, phys)
payload=[];
if isfield(options,'precision_backend_function')
    payload=drd_import.core.imported_swe_real_input('get',options,'frequency_hz');
    if isempty(payload), payload=drd_import.core.imported_swe_real_input('get',phys,'f'); end
    frequency=drd_import.core.imported_swe_real_input('visible',payload);
else
    frequency = options.frequency_hz;
end
if isempty(frequency)
    frequency = phys.f;
end
if ~isscalar(frequency) || ~isfinite(frequency) || frequency <= 0
    error('imported_swe:Metadata', 'A positive frequency is required.');
end
frequency = double(frequency);
end

function value = metadata_text(entry, name, fallback)
value = fallback;
if isfield(entry, name) && ~isempty(entry.(name))
    value = char(entry.(name));
end
end

function name = model_name(entry, options, stem, index)
name = metadata_text(entry, 'name', '');
if isempty(name)
    name = options.name;
end
if isempty(name)
    name = stem;
    if index > 1
        name = sprintf('%s %d', name, index);
    end
end
end

function value = polarization_metadata(entry, options)
value = metadata_text(entry, 'polarization', '');
if ~strcmpi(options.polarization, 'embedded')
    value = options.polarization;
end
if isempty(value)
    value = 'vector_field';
end
value = lower(strtrim(char(value)));
aliases = {'horizontal linear (x)', 'vertical linear (y)', ...
    'right hand circular', 'left hand circular'};
canonical = {'linear_x', 'linear_y', 'rhcp', 'lhcp'};
match = find(strcmp(value, aliases), 1);
if ~isempty(match)
    value = canonical{match};
end
if ~any(strcmp(value, {'linear_x', 'linear_y', 'rhcp', 'lhcp', ...
        'vector_field', 'unknown'}))
    value = 'vector_field';
end
end

function N = order_from_min_sphere(frequency_hz, radius_m)
k = 2*pi*frequency_hz/299792458;
kr = k*radius_m;
N = ceil(kr + max(3.6*kr^(1/3), 10));
end

function result = append_struct(result, value)
if isempty(result)
    result = value;
    return;
end
result_names = fieldnames(result);
value_names = fieldnames(value);
for index = 1:numel(value_names)
    name = value_names{index};
    if ~isfield(result, name)
        [result.(name)] = deal([]);
    end
end
for index = 1:numel(result_names)
    name = result_names{index};
    if ~isfield(value, name)
        value.(name) = [];
    end
end
value = orderfields(value, result);
result(end + 1) = value;
end

function value = canonical_choice(value, canonical, aliases, targets, name)
value = lower(strrep(strrep(strtrim(char(value)), '-', '_'), ' ', '_'));
match = find(strcmp(value, aliases), 1);
if ~isempty(match), value = targets{match}; end
if ~any(strcmp(value, canonical))
    error('imported_swe:Options', 'Unknown options.%s value: %s.', name, value);
end
end

function validate_nonnegative_scalar(value, name)
if ~isnumeric(value) || ~isscalar(value) || ~isreal(value) || ...
        ~isfinite(value) || value < 0
    error('imported_swe:Options', ...
        'options.%s must be a finite nonnegative scalar.', name);
end
end

function validate_phys(phys)
if ~isstruct(phys) || ~isscalar(phys)
    error('imported_swe:Physics', 'phys must be a scalar struct.');
end
required = {'f', 'k', 'mu_0', 'eps_0', 'eta_0_imp', ...
    'eta_0_admit', 'lambda', 'c'};
for index = 1:numel(required)
    name = required{index};
    if isfield(phys,'precision_original_f')
        p=drd_import.core.imported_swe_real_input('get',phys,name);
        if isempty(p) || size(p.real_components,1)~=1 || size(p.real_components,2)~=1 || ...
                ~any(p.real_components(:)) || phys.(name)<0
            error('imported_swe:Physics','phys.%s must be a positive scalar payload.',name);
        end
        continue;
    end
    if ~isfield(phys, name) || ~isnumeric(phys.(name)) || ...
            ~isscalar(phys.(name)) || ~isreal(phys.(name)) || ...
            ~isfinite(phys.(name)) || phys.(name) <= 0
        error('imported_swe:Physics', ...
            'phys.%s must be positive finite real.', name);
    end
end
if isfield(phys,'precision_original_f'), return; end
expected_k = 2*pi*phys.f/phys.c;
if abs(phys.k - expected_k)/max(abs(expected_k), realmin) > 1e-10
    error('imported_swe:Physics', ...
        'phys.k is inconsistent with phys.f and phys.c.');
end
end
