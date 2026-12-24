function [field, info] = ptd_shore_yaghjian(source, target, phys, options)
% Public precision boundary; physical kernels and backend selection follow below.
if nargin<1 || isempty(source), source=struct(); end
if nargin<2 || isempty(target), target=struct(); end
if nargin<3 || isempty(phys), phys=struct(); end
if nargin<4 || isempty(options), options=struct(); end
requested='fp64_compat';if isfield(options,'precision'),requested=options.precision;end
requested=drd_boc_closed_ptd.core.precision_io('mode',requested);
options.precision=requested;compute=requested;
conversion_started=tic;
[args,input_conversion]=drd_boc_closed_ptd.core.precision_io('inputs',compute,{source,target,phys,options},options);
source=args{1};
target=args{2};
phys=args{3};
options=args{4};
input_conversion.elapsed_seconds=toc(conversion_started);
[field,info]=evaluate(source,target,phys,options);
input_conversion.requested_precision=requested;
info.precision_io=input_conversion;
info.compute_precision=compute;
info.output_precision=compute;
end

function [field, info] = evaluate(source, target, phys, options)
%PTD_SHORE_YAGHJIAN Shore-Yaghjian PTD with reusable precision field payloads.
% Scaled/DD/QD/MPFR physical arrays accept numeric matrices, precision payload
% siblings, or payload structs directly. Compat keeps its historical flow.
% Precision: fp64_compat, fp64_scaled, double_double, quad_double, mpfr.
% Backend: mcode_serial, native_cpu, native_cpu_serial, openmp, cuda.
% MPFR requires native CPU; precision_bits defaults to 256.
if nargin<1,source=struct();end
if nargin<2,target=struct();end
if nargin<3,phys=struct();end
if nargin<4||isempty(options),options=struct();end
if ~isstruct(options),error('ptd_shore_yaghjian:Options','Options must be a struct.');end
precision='fp64_compat';
if isfield(options,'precision')&&~isempty(options.precision)
    precision=lower(strtrim(char(options.precision)));
end
aliases=struct('fp64','fp64_compat','fp64_compact','fp64_compat', ...
    'scaled','fp64_scaled','dd','double_double','qd','quad_double');
if isfield(aliases,precision),precision=aliases.(precision);end


if strcmp(precision,'fp64_compat')
    [field,info]=drd_boc_closed_ptd.backends.ptd_compat_dispatch(source,target,phys,options);
else
    [field,info]=drd_boc_closed_ptd.backends.ptd_precision_dispatch(source,target,phys,options,precision);
end
end
