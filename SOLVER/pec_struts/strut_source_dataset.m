function s=strut_source_dataset(kind,data,local)
% Wrap an existing SI dataset; its positions/vectors must be in the set frame.
if nargin<3,local=struct();end
assert(isstruct(data)&&isscalar(data),'Select one source dataset.');
o=struct('backend','mcode_serial','precision','fp64_compat');
switch kind
case {'currents','regular_swe'}
    need={'xyz_m','J_Apm','dS_m2'};assert(all(isfield(data,need)),'Expected xyz_m, J_Apm and dS_m2.');
    n=size(data.xyz_m,1);assert(n>0&&isequal(size(data.xyz_m),[n 3])&&isequal(size(data.J_Apm),[n 3])&&numel(data.dS_m2)==n);
    if strcmp(kind,'currents')
        o.algorithm='direct';s=struct('kind',kind,'source',data,'options',o);
    else
        assert(isfield(data,'ring_id')&&numel(data.ring_id)==n,'Regular SWE requires complete coaxial source rings with ring IDs.');
        assert(all(isfield(local,{'center_xyz_m','certified_radius_m','order_N','m_values'})));
        c=reshape(local.center_xyz_m,1,3);r=local.certified_radius_m;N=local.order_N;m=local.m_values;
        assert(isreal(c)&&all(isfinite(c))&&isscalar(r)&&isfinite(r)&&r>0&&isscalar(N)&&isfinite(N)&&N>=1&&N==fix(N));
        if isempty(m),m=-N:N;end
        assert(isreal(m)&&all(isfinite(m(:)))&&all(abs(m(:))<=N)&&all(m(:)==fix(m(:)))&&numel(unique(m))==numel(m));
        assert(all(sqrt(sum((data.xyz_m-c).^2,2))>=r),'A source lies inside the supplied source-free sphere.');
        o.algorithm='regular_local_standard';o.expansion=struct('center_xyz_m',c,'order_N',N,'m_values',reshape(m,1,[]));
        s=struct('kind',kind,'source',data,'options',o,'certified_radius_m',r);
    end
case 'outgoing_swe'
    assert(all(isfield(data,{'plan','Q','center_xyz_m','minimum_valid_radius_m'})),'Expected an outgoing SWE model with its original center and validity sphere.');
    r=data.minimum_valid_radius_m;c=reshape(data.center_xyz_m,1,3);assert(isscalar(r)&&isfinite(r)&&r>=0&&all(isfinite(c)));
    s=struct('kind',kind,'source',data,'options',o,'center_m',c,'source_radius_m',r);
    if isfield(data.plan,'phys')&&isfield(data.plan.phys,'k'),s.k=data.plan.phys.k;end
otherwise,error('Struts:SourceDataset','Unsupported dataset type.');
end
end
