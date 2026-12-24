function [field,info] = gaussian_precision_compiled(source,target,phys,options,precision)
%GAUSSIAN_PRECISION_COMPILED Fully scaled native/CUDA Gaussian physics and transport.
started=tic;
[p,n,default_power]=drd_boc_closed_gaussian.core.gaussian_parameter_payloads(source,target,phys,options);
[pol,far,current,model]=drd_boc_closed_gaussian.core.gaussian_precision_options(source,target,options);
bits=option(options,'precision_bits',256);
if strcmp(precision,'fp64_scaled'), bits=53; end
if strcmp(precision,'double_double'), bits=106; end
if strcmp(precision,'quad_double'), bits=212; end
if ~isscalar(bits) || ~isfinite(bits) || bits<53 || bits~=fix(bits)
    error('gaussian_source:InvalidPrecisionBits','precision_bits must be an integer >= 53.');
end
root=drd_boc_closed_gaussian.resource_path(fileparts(fileparts(mfilename('fullpath'))),'backends','native_cpu');
runtime=drd_boc_closed_gaussian.resource_path(root,'mpfr','runtime','windows-x64-threadsafe');
backend='native_cpu_openmp'; implementation='gaussian_precision_native_mex';
if strcmp(option(options,'backend','native_cpu'),'cuda')
    backend='cuda';
    root=drd_boc_closed_gaussian.resource_path(fileparts(root),'cuda');
    runtime=drd_boc_closed_gaussian.resource_path(root,'bin','gaussian_cuda_precision_backend.dll');
    implementation='gaussian_precise_cuda_mex';
end
host='matlab'; if exist('OCTAVE_VERSION','builtin'), host='octave'; end

if ~drd_boc_closed_gaussian.native('exists', 'core/gaussian_precision_compiled.m', implementation,'file')
    error('gaussian_source:BackendMissing','Build the selected solver-local Gaussian backend.');
end
[E,H,J,normalization,power,Ep,Hp,Jp,Np,Pp]=drd_boc_closed_gaussian.native('call', 'core/gaussian_precision_compiled.m', implementation, ...
    p,precision,bits,runtime,pol,far,current,default_power,n);
field=struct('xyz_m',drd_boc_closed_gaussian.core.gaussian_precision_payload('double',p.xyz), ...
    'E_Vpm',E,'H_Apm',H,'J_Apm',J, ...
    'E_precision_components',Ep,'H_precision_components',Hp, ...
    'representation','full_finite_distance_field', ...
    'illumination_model','none_all_points_evaluated','time_convention','exp(+j*omega*t)');
field.evaluated_model=model;
if current, field.normal_xyz=drd_boc_closed_gaussian.core.gaussian_precision_payload('double',p.normal); end
if current, field.J_precision_components=Jp; else, field.J_Apm=[]; end
for item={'E','H','J'}
    name=[item{1} '_precision_components'];
    if ~isfield(field,name), continue; end
    field.(name).precision=precision; field.(name).precision_bits=bits;
    if strcmp(precision,'fp64_scaled')
        scaled=drd_boc_closed_gaussian.core.gaussian_precision_payload('scaled',drd_boc_closed_gaussian.core.gaussian_precision_payload('read',field.(name)));
        if ~isempty(scaled), field.([item{1} '_mantissa_exponent'])=scaled; end
    end
end
detail=struct('backend',backend,'geometry_precision','selected_precision', ...
    'normalization_constant',normalization,'unnormalized_power_w',power, ...
    'precision',precision,'precision_bits',bits);
info=struct('algorithm',model,'backend',backend,'precision',precision, ...
    'precision_bits',bits,'elapsed_seconds',toc(started),'backend_info',detail);
info.normalization_constant=normalization;
if isfield(Hp,'observed_openmp_threads')
    info.backend_info.observed_openmp_threads=Hp.observed_openmp_threads;
    info.backend_info.openmp_enabled=Hp.openmp_enabled;
end
info.unnormalized_power_w=power;
Np.precision_bits=bits; Pp.precision_bits=bits;
info.normalization_precision_components=Np;
info.unnormalized_power_precision_components=Pp;
if strcmp(precision,'fp64_scaled')
    info.normalization_mantissa_exponent=drd_boc_closed_gaussian.core.gaussian_precision_payload('scaled', ...
        drd_boc_closed_gaussian.core.gaussian_precision_payload('read',Np));
    info.unnormalized_power_mantissa_exponent=drd_boc_closed_gaussian.core.gaussian_precision_payload('scaled', ...
        drd_boc_closed_gaussian.core.gaussian_precision_payload('read',Pp));
end
info.precision_scope='full_precision_propagation';
end
function v=option(s,n,d)
v=d; if isfield(s,n) && ~isempty(s.(n)), v=s.(n); end
end
