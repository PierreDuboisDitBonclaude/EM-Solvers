function [field,info]=ptd_compat_dispatch(source,target,phys,options)
%PTD_COMPAT_DISPATCH Select the unchanged historical PTD implementation.
root=fileparts(fileparts(mfilename('fullpath')));

% A precise sibling must not be silently ignored by the numeric baseline.
reject_precision_payloads(source);reject_precision_payloads(target);
reject_precision_payloads(phys);
if isfield(options,'settings'),reject_precision_payloads(options.settings);end
if ~isfield(options,'backend_function')||isempty(options.backend_function)
    backend='serial_mcode';
    if isfield(options,'backend')&&~isempty(options.backend)
        backend=lower(strtrim(char(options.backend)));
    end
    if any(strcmp(backend,{'serial_mcode','mcode_serial','mcode','serial'}))
        options.backend='mcode_serial';
    elseif any(strcmp(backend,{'native_cpu','native_cpu_serial','native_cpu_parallel','openmp'}))

        options.backend='native_cpu';
        options.backend_function=@drd_boc_closed_ptd.backends.native_cpu.fp64_compat.shared_native_cpu.ptd_shore_yaghjian_native_cpu;
    elseif any(strcmp(backend,{'cuda','cuda_fp64','cuda_mixed'}))

        options.backend='cuda';
        options.backend_function=@drd_boc_closed_ptd.backends.cuda.fp64_compat.po_cuda.ptd_shore_yaghjian_cuda;
    else
        error('ptd_shore_yaghjian:BackendUnavailable', ...
            'Backend %s is not implemented for fp64_compat.',backend);
    end
end
[field,info]=drd_boc_closed_ptd.backends.mcode.fp64_compat.ptd_shore_yaghjian_fp64_compat(source,target,phys,options);
end

function reject_precision_payloads(value)
if ~isstruct(value),return;end
names=fieldnames(value);
for j=1:numel(names)
    name=names{j};v=value.(name);
    if ~isempty(regexp(name,'_(precision_components|mantissa_exponent)$','once'))|| ...
            (isstruct(v)&&(isfield(v,'real_components')||isfield(v,'mantissa')))
        error('ptd_shore_yaghjian:CompatPrecisionInput', ...
            'fp64_compat uses historical numeric inputs. Select scaled/DD/QD/MPFR for precision payloads.');
    end
end
end
