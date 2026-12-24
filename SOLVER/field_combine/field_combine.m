function [result, info] = field_combine(field_stack, coefficients, phys, options)
%FIELD_COMBINE Sum at input/output precision, round only the completed output.
% Field inputs may be the existing stacked array/payload, or a cell of fields.
if nargin<1,field_stack=[];end
if nargin<2,coefficients=[];end
if nargin<3||isempty(phys),phys=struct();end
if nargin<4||isempty(options),options=struct();end
requested=precision_mode(options);
requested_bits=256;if isfield(options,'precision_bits'),requested_bits=options.precision_bits;end
state=drd_combine.core.precision_io('scan',{field_stack,coefficients});
compute=requested;bits=53;
if strcmp(requested,'mpfr'),bits=256;if isfield(options,'precision_bits'),bits=options.precision_bits;end
elseif strcmp(requested,'quad_double'),bits=212;
elseif strcmp(requested,'double_double'),bits=106;end
bits=max(bits,state.bits);
if bits>212,compute='mpfr';options.precision_bits=bits;
elseif bits>106,compute='quad_double';
elseif bits>53,compute='double_double';
elseif state.has_payload&&strcmp(requested,'fp64_compat'),compute='fp64_scaled';end
options.precision=compute;
field_stack=drd_combine.core.precision_io('stack',field_stack);
conversion_started=tic;
[args,input_conversion]=drd_combine.core.precision_io('inputs',compute,{field_stack,coefficients,phys},options);
input_conversion.elapsed_seconds=toc(conversion_started);
[result,info]=evaluate(args{1},args{2},args{3},options);
convert_output=~strcmp(compute,requested)||(strcmp(requested,'mpfr')&&bits~=requested_bits);
if convert_output
    output_options=options;output_options.precision=requested;
    output_options.precision_bits=requested_bits;
    value=drd_combine.core.precision_io('value',result.payload_precision_components,requested,output_options);
    for key={'payload_precision_components','payload_mantissa_exponent','scaled_format'}
        if isfield(result,key{1}),result=rmfield(result,key{1});end
    end
    if isnumeric(value),result.payload=value;
    else
        p=drd_combine.core.direct_precision_payload('read',value);
        result.payload=drd_combine.core.direct_precision_payload('double',p);
        result.payload_precision_components=value;
        if strcmp(requested,'fp64_scaled')
            result.scaled_format='BASE2_SCALED_COMPLEX_FP64';
            legacy=drd_combine.core.direct_precision_payload('scaled',p);
            if ~isempty(legacy),result.payload_mantissa_exponent=legacy;end
        end
    end
end
info.precision_io=input_conversion;
info.precision_io.requested_precision=requested;
info.compute_precision=compute;info.output_precision=requested;
info.output_conversion=struct('from',compute,'to',requested,'performed',convert_output);
info.compute_precision_bits=bits;
if isfield(result,'payload_precision_components')
    result.payload_precision_components.precision=requested;
    output_bits=53;
    if strcmp(requested,'double_double'),output_bits=106;elseif strcmp(requested,'quad_double'),output_bits=212;
    elseif strcmp(requested,'mpfr'),output_bits=requested_bits;end
    result.payload_precision_components.precision_bits=output_bits;
    info.output_precision_bits=output_bits;
end
end

function [result, info] = evaluate(field_stack, coefficients, phys, options)
%FIELD_COMBINE Public precision-dispatching solver entry point.
if nargin < 1, field_stack = []; end
if nargin < 2, coefficients = []; end
if nargin < 3, phys = struct(); end
if nargin < 4 || isempty(options), options = struct(); end
precision = precision_mode(options);
options.precision = precision;
if ~strcmp(precision, 'fp64_compat')
    [result, info] = drd_combine.core.field_combine_transport_dispatch(field_stack, coefficients, phys, options);
    return;
end
drd_combine.core.direct_precision_payload('reject', field_stack, coefficients);
options = configure_backend(options);
[result, info] = drd_combine.backends.mcode.fp64_compat.field_combine_fp64_compat( ...
    field_stack, coefficients, phys, options);
end

function options = configure_backend(options)
if isfield(options, 'backend_function') && ~isempty(options.backend_function)
    return;
end
backend = 'mcode_serial';
if isfield(options, 'backend') && ~isempty(options.backend)
    backend = lower(strtrim(char(options.backend)));
end
root = fileparts(mfilename('fullpath'));
if any(strcmp(backend, ...
        {'serial_mcode', 'mcode_serial', 'mcode', 'serial'}))
    return;
end
if any(strcmp(backend, ...
        {'native_cpu', 'native_cpu_parallel', 'openmp'}))

    options.backend_function = @drd_combine.backends.native_cpu.fp64_compat.field_combine_fp64_compat_native;
    return;
end
if any(strcmp(backend, {'cuda', 'cuda_fp64'}))

    options.backend_function = @drd_combine.backends.cuda.fp64_compat.field_combine_cuda_fp64_compat;
    return;
end
error('field_combine:BackendUnavailable', ...
    'Backend %s is not implemented for fp64_compat.', backend);
end

function mode = precision_mode(options)
mode = 'fp64_compat';
if isfield(options, 'precision') && ~isempty(options.precision)
    mode = lower(strtrim(char(options.precision)));
end
aliases = struct('fp64', 'fp64_compat', 'fp64_compact', 'fp64_compat', ...
    'scaled', 'fp64_scaled', 'dd', 'double_double', ...
    'qd', 'quad_double');
if isfield(aliases, mode), mode = aliases.(mode); end
end
