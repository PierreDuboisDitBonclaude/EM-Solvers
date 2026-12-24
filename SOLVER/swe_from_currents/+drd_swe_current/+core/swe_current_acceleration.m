function varargout=swe_current_acceleration(action,varargin)
% Precise backend-matched geometry, Fourier sums and ring-blocked projection.
if strcmp(action,'project')
    N=varargin{1};source=varargin{3};m=varargin{4};o=varargin{5};
    result=invoke(2,o.current_transport,source.ring_id,m,N,o);
    Q1=complex(result.q1r,result.q1i);Q2=complex(result.q2r,result.q2i);
    detail=struct('implementation',['accelerated_' o.backend '_ring_blocked'], ...
        'precision',o.precision,'parallel_execution',strcmp(o.backend,'cuda')||result.workers_used>1, ...
        'openmp_threads_used',result.workers_used,'ring_batch_used',result.batch_used, ...
        'elapsed_seconds',result.seconds,'preparation_seconds',result.preparation_seconds, ...
        'spectrum_seconds',result.spectrum_seconds,'projection_seconds',result.projection_seconds, ...
        'Q1_precision',family(result,'q1',o.precision),'Q2_precision',family(result,'q2',o.precision));
    varargout={Q1,Q2,detail};
elseif strcmp(action,'geometry')
    w=varargin{1};o=varargin{2};result=invoke(0,w,ones(w(1),1),[],1,o);
    varargout={result.geometry,result.shift,result};
elseif strcmp(action,'spectrum')
    source=varargin{1};m=varargin{2};N=varargin{3};o=varargin{4};
    result=invoke(1,o.current_transport,source.ring_id,m,N,o);varargout={result.energy,result};
else,error('swe_from_currents:AccelerationAction','Unknown acceleration action.');end
end

function result=invoke(action,wire,ids,m,N,o)
started=tic;ids=ids(:);
if all(diff(ids)>=0)
    order=(1:numel(ids)).';starts=int64([0;find(diff(ids)~=0);numel(ids)]);
else
    names=unique(ids,'stable');[~,groups]=ismember(ids,names);[groups,order]=sort(groups);
    starts=int64([0;find(diff(groups)~=0);numel(ids)]);
    wire=drd_swe_current.core.swe_current_transport('reorder',wire,order);
end
switch o.precision
    case 'fp64_scaled',limbs=1;
    case 'double_double',limbs=2;
    case 'quad_double',limbs=4;
    otherwise,error('swe_from_currents:AccelerationPrecision','Unsupported accelerated precision.');
end
host='matlab';if exist('OCTAVE_VERSION','builtin'),host='octave';end
backend=o.backend;if any(strcmp(backend,{'openmp','native_cpu_parallel','native_cpu_serial'})),backend='native_cpu';end
library='';
if strcmp(backend,'cuda')
    name=['drd_swe_current.backends.cuda.bin.' host '.swe_current_accelerated_mex'];
    root=fileparts(fileparts(mfilename('fullpath')));library=fullfile(root,'+backends','+cuda','+bin','swe_current_accelerated.dll');
else
    name=['drd_swe_current.backends.native_cpu.accelerated.bin.' host '.swe_current_accelerated_mex'];
end
assert(~isempty(which(name)),'Build the precise current acceleration backends first.');
batch=option(o,'current_ring_block_size',512);workers=option(o,'threads',0);
assert(isscalar(batch)&&isfinite(batch)&&batch==fix(batch)&&batch>=32&&batch<=4096, ...
    'current_ring_block_size must be an integer between 32 and 4096.');
if strcmp(o.backend,'native_cpu_serial'),workers=1;end
result=feval(name,double(action),wire,starts,double(m(:)),double(N),double(limbs),double(batch),double(workers),library);
if action==0
    geometry=result.geometry;result.geometry(order,:)=geometry;
end
result.wall_seconds=toc(started);
end
function value=option(o,key,fallback),value=fallback;if isfield(o,key),value=o.(key);end,end
function p=family(r,prefix,precision)
L=1;if strcmp(precision,'double_double'),L=2;elseif strcmp(precision,'quad_double'),L=4;end
p=struct('format_id','drd_binary_limb_complex_v1','precision',precision,'precision_bits',53*L, ...
    'component_count',L,'real_limb',r.([prefix 'rl']),'imag_limb',r.([prefix 'il']), ...
    'real_exponent2',r.([prefix 're']),'imag_exponent2',r.([prefix 'ie']));
end
