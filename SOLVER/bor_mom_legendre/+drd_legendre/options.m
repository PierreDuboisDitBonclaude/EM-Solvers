function o=options(o)
d=struct('operation','solve','backend','mcode_serial','precision','fp64_compat', ...
 'surface_kind','open','basis_order',3,'geometry_order',3,'meridian_segment_count',12, ...
 'quadrature_order',6,'near_quadrature_order',9,'singular_quadrature_order',12, ...
 'field_quadrature_order',8,'near_distance_ratio',1.25,'phi_count',96, ...
 'rhs_phi_count',24,'synthesis_phi_count',96,'m_values',[-1 1], ...
 'time_convention','exp(-iwt)','closed_thickness_m',.002,'closed_offset_sign',-1, ...
 'native_threads',0,'precision_bits',192,'member_id','','estimate_condition',false);
if isfield(o,'execution_backend')&&~isfield(o,'backend')
 a={'single_cpu','parallel_cpu','cuda'};b={'mcode_serial','native_cpu','cuda'};
 j=find(strcmp(a,o.execution_backend),1);assert(~isempty(j),'Invalid execution_backend.');o.backend=b{j};
end
for f=fieldnames(d).',n=f{1};if ~isfield(o,n)||isempty(o.(n)),o.(n)=d.(n);end,end
assert(ismember(o.surface_kind,{'open','closed'})&&ismember(o.time_convention,{'exp(-iwt)','exp(+iwt)'}),'Invalid surface or phasor.');
for f={'basis_order','geometry_order','meridian_segment_count','quadrature_order','near_quadrature_order','singular_quadrature_order','field_quadrature_order','phi_count','rhs_phi_count','synthesis_phi_count'}
 x=o.(f{1});assert(isnumeric(x)&&isscalar(x)&&isfinite(x)&&x>=1&&x==fix(x),['Invalid ' f{1}]);
end
assert(o.basis_order<=12&&o.geometry_order<=4,'Supported current degrees 1..12 and geometry degrees 1..4.');
assert(o.quadrature_order>=o.basis_order+1&&o.near_quadrature_order>=o.quadrature_order&&o.singular_quadrature_order>=o.quadrature_order&&o.field_quadrature_order>=o.basis_order+1,'Quadrature orders must resolve the current basis.');
m=o.m_values;assert(isnumeric(m)&&isreal(m)&&isvector(m)&&all(isfinite(m))&&all(m==fix(m))&&numel(unique(m))==numel(m),'Invalid Fourier mode list.');
o.m_values=m(:).';assert(o.rhs_phi_count>2*max(abs(m))&&o.synthesis_phi_count>2*max(abs(m))&&o.phi_count>=16&&o.phi_count>2*max(abs(m)),'Insufficient angular samples.');
assert(isscalar(o.near_distance_ratio)&&isfinite(o.near_distance_ratio)&&o.near_distance_ratio>=0,'Invalid near-distance ratio.');
assert(isscalar(o.native_threads)&&o.native_threads>=0&&o.native_threads==fix(o.native_threads),'Invalid CPU thread count.');
assert(isscalar(o.estimate_condition)&&ismember(o.estimate_condition,[0 1]),'Invalid condition-estimate flag.');
assert(ismember(o.backend,{'mcode_serial','native_cpu','cuda'}),'Unknown Legendre backend.');
assert(strcmp(o.precision,'fp64_compat')||(strcmp(o.backend,'mcode_serial')&&strcmp(o.precision,'fp64_scaled'))|| ...
 (strcmp(o.backend,'native_cpu')&&ismember(o.precision,{'double_double','quad_double','mpfr'})),'Unsupported Legendre backend/precision.');
end
