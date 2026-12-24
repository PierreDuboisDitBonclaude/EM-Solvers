function [o,report]=spectrum(o,counts,selected)
% Band shared by all rings; an even Nyquist sample represents one signed bin.
assert(~isempty(counts)&&all(counts>0),'Green:RingCounts','Nonempty rings are required.');
n=min(counts); available=-floor(n/2):ceil(n/2)-1;
explicit=isfield(o,'m_values')&&~isempty(o.m_values);
policy='all';if explicit,policy='manual';end
if isfield(o,'mode_policy'),policy=o.mode_policy;end
switch policy
    case 'all'
        if explicit && ~isequal(sort(o.m_values(:).'),available)
            error('Green:ModeConflict','Full spectrum cannot be combined with a reduced m_values list.');
        end
        o.m_values=available;
    case 'manual'
        assert(explicit && isnumeric(o.m_values) && isreal(o.m_values) && isvector(o.m_values) && ...
            all(ismember(o.m_values(:),available)),'Green:Modes','Specify signed modes in the common Nyquist range.');
        o.m_values=unique(o.m_values(:).','stable');
    case 'adaptive'
        assert(~explicit,'Green:ModeConflict','Adaptive selection cannot be combined with m_values.');
    otherwise,error('Green:ModePolicy','Choose all, adaptive or manual.');
end
if nargin<3,report=[];return;end
selected=selected(:).'; missing=setdiff(available,selected);
report=struct('policy',policy,'available_m',available,'selected_m',selected, ...
    'omitted_m',missing,'available_count',n,'selected_count',numel(selected), ...
    'restricted',~isempty(missing),'common_ring_limit',max(counts)>n, ...
    'min_ring_samples',n,'max_ring_samples',max(counts),'bins_outside_common',sum(counts(:)-n), ...
    'convergence_verified',false,'warning','');
if ~isempty(missing)
    report.warning=sprintf('Restricted spectrum: %d of %d common modes. Not a full-field reconstruction.',numel(selected),n);
end
if max(counts)>n
    report.warning=strtrim(sprintf('%s Common band limited to %d modes; rings have %d to %d samples. Check azimuthal convergence.', ...
        report.warning,n,n,max(counts)));
end
end
