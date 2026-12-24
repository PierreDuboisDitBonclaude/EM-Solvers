function modes = swe_from_currents_sparse_modes(N,m_values,q1,q2,precise_views)
%SPARSE_MODES Build an exact compact Hansen representation for active m.
% q1 and q2 contain unscaled Hansen coefficients, with degree n in rows.

if nargin<5, precise_views=false; end
validateattributes(N,{'numeric'},{'scalar','integer','positive'});
validateattributes(m_values,{'numeric'},{'real','finite','vector','integer'});
m_values=double(m_values(:));
if any(abs(m_values)>N) || numel(unique(m_values))~=numel(m_values)
    error('swe_from_currents:SparseMIndex','m values must be unique integers in [-N,N].');
end
active_count=numel(m_values);
if active_count==1 && isvector(q1), q1=reshape(q1,[],1); end
if active_count==1 && isvector(q2), q2=reshape(q2,[],1); end
if ~isnumeric(q1) || ~isnumeric(q2) || ~isequal(size(q1),[N,active_count]) ...
        || ~isequal(size(q2),[N,active_count])
    error('swe_from_currents:SparseMShape','q1 and q2 must have size N x number_of_m.');
end
if ~precise_views && (any(~isfinite(real(q1(:)))) || any(~isfinite(imag(q1(:)))) ...
        || any(~isfinite(real(q2(:)))) || any(~isfinite(imag(q2(:)))))
    error('swe_from_currents:SparseMFinite','Sparse Hansen coefficients must be finite.');
end

keep=false(active_count,1);
end_degree=zeros(active_count,1);
for index=1:active_count
    start=max(1,abs(m_values(index)));
    if start>1 && any(q1(1:start-1,index)~=0 | q2(1:start-1,index)~=0)
        error('swe_from_currents:SparseMPhysical','Coefficients with n < max(1,abs(m)) are invalid.');
    end
    last=find(q1(:,index)~=0 | q2(:,index)~=0,1,'last');
    if precise_views, last=N; end
    if ~isempty(last)
        keep(index)=true;
        end_degree(index)=last;
    end
end
m_values=m_values(keep);
q1=q1(:,keep); q2=q2(:,keep); end_degree=end_degree(keep);
active_count=numel(m_values);
start_degree=max(1,abs(m_values));
lengths=end_degree-start_degree+1;
offsets=[0;cumsum(lengths)];
value_count=offsets(end);
q1_scaled=complex(zeros(value_count,1));
q2_scaled=complex(zeros(value_count,1));
recurrence_a=zeros(value_count,1);
recurrence_b=zeros(value_count,1);
for index=1:active_count
    n=(start_degree(index):end_degree(index)).';
    destination=offsets(index)+(1:length(n));
    alpha=1./sqrt(2*pi*n.*(n+1));
    if m_values(index)>0, alpha=alpha*((-1)^m_values(index)); end
    q1_scaled(destination)=alpha.*q1(n,index);
    q2_scaled(destination)=alpha.*q2(n,index);
    usable=n>=abs(m_values(index))+2;
    if any(usable)
        nn=n(usable); mm=abs(m_values(index));
        denominator=nn.^2-mm^2;
        recurrence_a(destination(usable))=sqrt((4*nn.^2-1)./denominator);
        recurrence_b(destination(usable))=sqrt( ...
            ((2*nn+1).*((nn-1).^2-mm^2))./((2*nn-3).*denominator));
    end
end

modes=struct('format','SWE_SPARSE_M_FP64','storage','sparse_m', ...
    'version',1,'N',N, ...
    'm',m_values,'start_degree',start_degree,'end_degree',end_degree, ...
    'offsets',offsets,'q1_scaled',q1_scaled,'q2_scaled',q2_scaled, ...
    'recurrence_a',recurrence_a,'recurrence_b',recurrence_b, ...
    'active_m_count',active_count,'packed_degree_slots',value_count, ...
    'precision','FP64','alpha_prepared',true,'disk_catalog_required',false, ...
    'bytes',48*value_count+8*active_count+8*(active_count+1));
end
