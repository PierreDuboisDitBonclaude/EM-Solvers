function [field,info]=ptd_precision_dispatch(source,target,phys,options,precision)
%PTD_PRECISION_DISPATCH Raw-input transport and backend selection, not physics.
root=fileparts(fileparts(mfilename('fullpath')));
if strcmp(precision,'fp64_compat')
    error('ptd_shore_yaghjian:BackendContract','Compatibility uses the historical PTD dispatcher.');
end
[data,meta]=drd_boc_closed_ptd.core.ptd_precision_input(source,target,phys,options,precision);
backend=lower(char(option(options,'backend','mcode_serial')));
if strcmp(precision,'mpfr') && ~isfield(options,'backend'),backend='native_cpu';end
serial=any(strcmp(backend,{'serial_mcode','mcode_serial','mcode','serial'}));
native=any(strcmp(backend,{'native_cpu','native_cpu_serial','native_cpu_parallel','openmp'}));
cuda=any(strcmp(backend,{'cuda','cuda_fp64','cuda_mixed'}));
if ~serial && ~native && ~cuda
    error('ptd_shore_yaghjian:BackendUnavailable','Unknown backend %s.',backend);
end
if strcmp(precision,'mpfr') && ~native
    error('ptd_shore_yaghjian:BackendUnavailable','MPFR requires native_cpu.');
end
if isfield(options,'backend_function') && ~isempty(options.backend_function)
    error('ptd_shore_yaghjian:BackendContract', ...
        'Prepared-double backend_function hooks cannot accept the raw precision contract. Select backend by name.');
end
workers=option(options,'worker_count',0);
if ~isnumeric(workers)||~isscalar(workers)||~isfinite(workers)||workers<0||workers~=fix(workers)
    error('ptd_shore_yaghjian:Workers','worker_count must be a nonnegative integer.');
end
if strcmp(backend,'native_cpu_serial'),workers=1;end
started=tic;actual_workers=[];
if serial
    [ec,hc]=drd_boc_closed_ptd.core.ptd_precision_mcode_core(data,meta);
    backend='mcode_serial'; implementation='mcode_raw_physical_core';
else
    environment='matlab';
    if exist('OCTAVE_VERSION','builtin')~=0,environment='octave';end
    if cuda
        folder=drd_boc_closed_ptd.resource_path(root,'backends','cuda');fn='ptd_transport_cuda_mex';
        runtime=drd_boc_closed_ptd.resource_path(folder,'bin','ptd_transport_cuda.dll');
        backend='cuda';implementation='cuda_raw_physical_core';
    else
        folder=drd_boc_closed_ptd.resource_path(root,'backends','native_cpu');fn='ptd_transport_native_mex';
        runtime=drd_boc_closed_ptd.resource_path(folder,'mpfr','runtime','windows-x64-threadsafe');
        backend='native_cpu';implementation='native_openmp_raw_physical_core';
    end

    if drd_boc_closed_ptd.native('exists', 'backends/ptd_precision_dispatch.m', fn,'file')~=3
        error('ptd_shore_yaghjian:BackendMissing', ...
            'Build the solver-local backend with build_ptd_transport.');
    end
    config=[meta.ns,meta.nt,meta.input_limbs,meta.limbs,meta.code,meta.bits,workers,meta.flags];
    if native
        [ec,hc,actual_workers]=drd_boc_closed_ptd.native('call', 'backends/ptd_precision_dispatch.m', fn,data,config,runtime);
    else
        [ec,hc]=drd_boc_closed_ptd.native('call', 'backends/ptd_precision_dispatch.m', fn,data,config,runtime);
    end
end
if ~isequal(size(ec),[3*meta.nt,4*meta.limbs])||~isequal(size(hc),size(ec))
    error('ptd_shore_yaghjian:BackendContract', ...
        'Rebuild the selected PTD backend: per-limb exponent transport v2 is required.');
end
if any(~isfinite(ec(:)))||any(~isfinite(hc(:)))
    error('ptd_shore_yaghjian:PrecisionRange', ...
        'The selected arithmetic exceeded its exponent range or produced an invalid physical value.');
end
ce=logical(option(options,'calculate_electric',true));
ch=logical(option(options,'calculate_magnetic',true));
field=struct('E_Vpm',[],'H_Apm',[],'time_convention','exp(+j*omega*t)');
if ce
    field.E_precision_components=payload(ec,meta);
    field.E_Vpm=visible(field.E_precision_components);
end
if ch
    field.H_precision_components=payload(hc,meta);
    field.H_Apm=visible(field.H_precision_components);
end
if meta.code==2
    if ce
        a=scaled_alias(field.E_precision_components);
        if ~isempty(a),field.E_mantissa_exponent=a;end
    end
    if ch
        a=scaled_alias(field.H_precision_components);
        if ~isempty(a),field.H_mantissa_exponent=a;end
    end
end
field.precision=precision;
field.precision_format='COMPLEX_BINARY_COMPONENTS_WITH_EXPONENTS';
if strcmp(meta.mode,'near')
    field.xyz_m=input_visible(meta.target_payload);
    field.xyz_m_precision_components=input_payload(meta.target_payload);
    field.representation='full_finite_distance_field';
else
    % Metadata only: the radiation calculation normalized in its own precision.
    v=meta.target_payload;exponents=v.er;
    exponents(v.r==0)=-Inf;scale=max(max(exponents,[],3),[],2);
    d=sum(pow2(v.r,bsxfun(@minus,v.er,scale)),3);
    d=bsxfun(@rdivide,d,max(abs(d),[],2));
    d=bsxfun(@rdivide,d,sqrt(sum(d.^2,2)));
    field.direction_xyz=d;
    field.direction_xyz_input_precision_components=input_payload(v);
    field.observation_radius_m=input_visible(meta.radius_payload);
    field.observation_radius_m_precision_components=input_payload(meta.radius_payload);
    field.representation='asymptotic_field_at_radius';
end
detail=struct('implementation',implementation,'precision_propagated',true, ...
    'worker_count',workers,'source_point_count',meta.ns,'target_point_count',meta.nt);
if ~isempty(actual_workers),detail.actual_worker_count=actual_workers;end
info=struct('algorithm','shore_yaghjian_1987','backend',backend, ...
    'precision',precision,'precision_bits',meta.bits, ...
    'precision_scope','raw_inputs_physical_preparation_evaluation_accumulation_and_output', ...
    'elapsed_seconds',toc(started),'backend_info',detail);
end

function p=input_payload(v)
p=struct('real_components',v.r,'imag_components',v.i, ...
    'real_exponent2',v.er,'imag_exponent2',v.ei,'component_count',size(v.r,3));
end

function v=input_visible(p)
v=complex(sum(pow2(p.r,p.er),3),sum(pow2(p.i,p.ei),3));
if all(p.i(:)==0),v=real(v);end
end

function p=payload(a,m)
n=m.nt;l=m.limbs;
p=struct('real_components',reshape(a(:,1:l),[n,3,l]), ...
    'imag_components',reshape(a(:,l+(1:l)),[n,3,l]), ...
    'real_exponent2',reshape(a(:,2*l+(1:l)),[n,3,l]), ...
    'imag_exponent2',reshape(a(:,3*l+(1:l)),[n,3,l]),'component_count',l, ...
    'precision_bits',m.bits,'format_id','drd_complex_binary_components_v1');
if m.code~=5,bits=[53,53,106,212];p.precision_bits=bits(m.code);end
% Preserve historical unscaled DD/QD components wherever every limb fits.
% Out-of-range values retain normalized limbs and explicit exponents.
if m.code==3||m.code==4
    for part={'real','imag'}
        c=[part{1} '_components'];e=[part{1} '_exponent2'];
        values=reshape(p.(c),[],l);exponents=reshape(p.(e),[],l);
        for row=1:size(values,1)
            converted=pow2(values(row,:),exponents(row,:));
            if all(isfinite(converted))&&all(pow2(converted,-exponents(row,:))==values(row,:))
                values(row,:)=converted;exponents(row,:)=0;
            end
        end
        p.(c)=reshape(values,[n,3,l]);p.(e)=reshape(exponents,[n,3,l]);
    end
end
end

function v=visible(p)
v=complex(sum(pow2(p.real_components,p.real_exponent2),3), ...
    sum(pow2(p.imag_components,p.imag_exponent2),3));
end

function s=scaled_alias(p)
e=max(p.real_exponent2,p.imag_exponent2);
r=pow2(p.real_components,p.real_exponent2-e);
i=pow2(p.imag_components,p.imag_exponent2-e);
if any(any(pow2(r,e-p.real_exponent2)~=p.real_components))|| ...
        any(any(pow2(i,e-p.imag_exponent2)~=p.imag_components))
    s=[];return;
end
s=struct('mantissa',complex(r,i),'exponent2',e);
end

function v=option(s,n,f)
v=f;if isfield(s,n)&&~isempty(s.(n)),v=s.(n);end
end
