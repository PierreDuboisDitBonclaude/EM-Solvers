function buffer = swe_field_geometry_input(radius, options, phys)
%SWE_FIELD_GEOMETRY_INPUT Preview plane plus exact mantissa/exponent planes.
% Physical columns retain the original 24-column layout. Column 40 is wire L.
points = numel(radius); L = drd_bor_closed_swe.core.swe_field_real_input('layout',options);
buffer = zeros(points,40,1+2*L);
buffer(:,1,1) = radius(:);
if nargin>=3 && all(isfield(phys,{'f','c','eps_0','mu_0'}))
    buffer(:,21:24,1) = repmat([phys.f,phys.c,phys.eps_0,phys.mu_0],points,1);
end
buffer(:,25:26,1) = repmat([phys.k,phys.eta_0_admit],points,1);
if ~all(isfield(phys,{'f','c','eps_0','mu_0'})), buffer(:,27:28,1)=1; end
buffer(:,40,1) = L;
if isfield(options,'native_worker_count'), buffer(:,33,1)=options.native_worker_count; end
if isfield(options,'precision_geometry')
    g = options.precision_geometry;
    if ~isfield(options,'precision_generated_grid'), buffer(:,2:4,1) = g.xyz; end
    buffer(:,5:13,1) = repmat(reshape(g.rotation,1,9),points,1);
    buffer(:,14:16,1) = repmat(reshape(g.origin,1,3),points,1);
    buffer(:,17:19,1) = repmat(reshape(g.center,1,3),points,1);
    buffer(:,20,1) = 1+double(g.farfield);
end
buffer(:,:,2) = buffer(:,:,1);
if isfield(options,'precision_inputs')
    p = options.precision_inputs;
    if ~isfield(options,'precision_generated_grid')
        if buffer(1,20,1)==1, buffer=put(buffer,2:4,p.xyz,L);
        else, buffer=put(buffer,2:4,p.direction,L); end
    end
    buffer=put(buffer,5:13,p.rotation,L);
    buffer=put(buffer,14:16,p.origin,L);
    buffer=put(buffer,17:19,p.center,L);
    buffer=put(buffer,21,p.f,L); buffer=put(buffer,22,p.c,L);
    buffer=put(buffer,23,p.eps_0,L); buffer=put(buffer,24,p.mu_0,L);
    buffer=put(buffer,25,p.k,L); buffer=put(buffer,26,p.eta_0_admit,L);
    buffer=put(buffer,29,p.eta_0_imp,L); buffer=put(buffer,30,p.lambda,L);
    buffer(:,27,1)=p.k_mode; buffer(:,28,1)=p.eta_mode;
    buffer(:,31,1)=p.global_center;
    buffer=put(buffer,32,p.minimum_valid_radius_m,L);
end
if isfield(options,'precision_generated_grid')
    grid = options.precision_generated_grid;
    buffer(:,2,1) = mod((0:points-1)',grid.ps);
    buffer(:,3,1) = grid.ts;
    buffer(:,4,1) = reshape(repmat(grid.mu(:).',grid.ps,1),[],1);
    buffer(:,20,1) = 3;
end
end

function b=put(b,columns,p,L)
if isempty(p), return; end
values=reshape(p.real_components,[],p.component_count);
exponents=reshape(p.real_exponent2,[],p.component_count);
points=size(b,1);
if size(values,1)==numel(columns)
    values=repmat(reshape(values,1,numel(columns),[]),points,1,1);
    exponents=repmat(reshape(exponents,1,numel(columns),[]),points,1,1);
elseif size(values,1)==points*numel(columns)
    values=reshape(values,points,numel(columns),[]);
    exponents=reshape(exponents,points,numel(columns),[]);
else
    error('swe_field:PhysicalInputSize','Physical geometry has incompatible dimensions.');
end
b(:,columns,2:1+L)=0; b(:,columns,2+L:1+2*L)=0;
b(:,columns,2:1+p.component_count)=values;
b(:,columns,2+L:1+L+p.component_count)=double(exponents);
b(:,columns,1)=sum(pow2(values,double(exponents)),3);
end
