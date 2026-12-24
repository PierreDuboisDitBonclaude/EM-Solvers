function [result, info] = field_combine_transport_dispatch(field_stack, coefficients, phys, options)
%FIELD_COMBINE_TRANSPORT_DISPATCH Validate, dispatch and package precise sums.
started=tic; %#ok<NASGU>
p=drd_combine.core.direct_precision_payload('read',field_stack);
w=drd_combine.core.direct_precision_payload('read',coefficients);
count=prod(w.value_size); shape=p.value_size;
if numel(shape)==2 && count==1
    output_shape=shape;
else
    assert(shape(end)==count,'field_combine:SizeMismatch','The last field dimension must equal the coefficient count.');
    output_shape=shape(1:end-1);
    if numel(output_shape)<2, output_shape=[output_shape,1]; end
end
[backend,n,bits]=drd_combine.core.direct_transport_backend(options,'field_combine');
rows=prod(output_shape);
if strcmp(backend,'mcode_serial')
    out=drd_combine.core.field_combine_scaled_vector_core(p,w,rows,count,n);
else
    out=drd_combine.core.direct_transport_native('field_combine',backend,n,bits,{p,w},[rows,count],options);
end
out.component_count=n; out.value_size=output_shape;
result=struct('payload',drd_combine.core.direct_precision_payload('double',out), ...
    'kind',option(options,'kind','field'), ...
    'payload_precision_components',drd_combine.core.direct_precision_payload('pack',out,output_shape));
if n==1
    legacy=drd_combine.core.direct_precision_payload('scaled',out);
    if ~isempty(legacy),result.payload_mantissa_exponent=legacy;end
    result.scaled_format='BASE2_SCALED_COMPLEX_FP64';
end
info=struct('algorithm','coherent_sum','backend',backend,'precision',options.precision, ...
    'precision_bits',bits,'elapsed_seconds',toc(started),'precision_propagated',true, ...
    'backend_info',struct('precision_propagated',true,'mantissa_exponent_propagated',true, ...
    'parallel_execution',strcmp(backend,'native_cpu_openmp') && rows>128 && ...
    ~strcmp(option(options,'backend',''),'native_cpu_serial') && option(options,'threads',0)~=1));
end
function v=option(s,k,f), v=f; if isfield(s,k), v=s.(k); end; end
