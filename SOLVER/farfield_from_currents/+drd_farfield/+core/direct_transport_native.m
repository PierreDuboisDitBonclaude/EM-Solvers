function varargout=direct_transport_native(solver,backend,n,bits,inputs,sizes,options)
%DIRECT_TRANSPORT_NATIVE Marshal retained limbs to the selected native kernel.
root=fileparts(which(solver));
meta=zeros(3,numel(inputs)); data=[];
for j=1:numel(inputs)
    p=inputs{j}; meta(:,j)=[size(p.real_components,1);p.component_count;numel(data)];
    data=[data;p.real_components(:);p.imag_components(:);p.real_exponent2(:);p.imag_exponent2(:)]; %#ok<AGROW>
end
environment='matlab'; if exist('OCTAVE_VERSION','builtin'),environment='octave';end
code=n; if strcmp(options.precision,'mpfr'),code=0;end
threads=0;
if isfield(options,'threads'),threads=options.threads;end
if isfield(options,'backend') && strcmp(options.backend,'native_cpu_serial'),threads=1;end
assert(isnumeric(threads)&&isscalar(threads)&&isfinite(threads)&&threads>=0&&threads==fix(threads), ...
    'direct_precision:Threads','threads must be a nonnegative integer.');
if strcmp(backend,'cuda')
    base=drd_farfield.resource_path(root,'backends','cuda'); name=[solver '_transport_cuda_mex'];
    extension='.so'; if ispc,extension='.dll';elseif ismac,extension='.dylib';end
    library=drd_farfield.resource_path(base,'bin',[solver '_transport_cuda' extension]);
else
    base=drd_farfield.resource_path(root,'backends','native_cpu');name=[solver '_transport_mex'];library='';
end

assert(drd_farfield.native('exists', 'core/direct_transport_native.m', name,'file')==3,'direct_precision:BackendMissing', ...
    'Build the solver-local backend with build_direct_transport (CPU) or build_direct_transport_cuda (CUDA).');
runtime=drd_farfield.resource_path(root,'backends','native_cpu','mpfr','runtime','windows-x64-threadsafe');
[r,i,re,ie]=drd_farfield.native('call', 'core/direct_transport_native.m', name,data,meta,double(sizes),code,double(bits),runtime,double(threads),library);
assert(all(isfinite([r(:);i(:);re(:);ie(:)])),'direct_precision:Nonfinite', ...
    'The calculation produced nonfinite components. Check nonzero directions and denominators; for |phase| > 2^40 use native MPFR.');
for j=1:size(r,3)
    varargout{j}=struct('real_components',r(:,:,j),'imag_components',i(:,:,j), ...
        'real_exponent2',re(:,:,j),'imag_exponent2',ie(:,:,j),'component_count',n);
end
end
