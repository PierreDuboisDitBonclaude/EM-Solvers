function [state, info] = swe_prepared_precision_prepare(model, options)
%SWE_PREPARED_PRECISION_PREPARE Pack selected m without a dense all-m array.
if nargin<2, options=struct(); end
started=tic;
precision=drd_swe_field.core.precision_io('mode',option(options,'precision','fp64_scaled'));
names={'fp64_scaled','double_double','quad_double'}; counts=[1 2 4];
index=find(strcmp(precision,names),1);
if isempty(index), error('swe_field:PreparedPrecision','Expected Scaled, DD or QD.'); end
L=counts(index);N=double(model.order_N);
variant=option(options,'prepared_variant','sparse_m');
if ~any(strcmp(variant,{'sparse_m','sparse_m_farfield'}))
    error('swe_field:PreparedVariant','Scaled/DD/QD preparation supports sparse_m and sparse_m_farfield.');
end
if ~isscalar(N)||~isfinite(N)||N<1||N~=fix(N)||N>1e7
    error('swe_field:PreparedOrder','Invalid SWE order.');
end
retained=option(model,'Q_precision',[]);
if ~isempty(retained)
    if ~strcmp(retained.format_id,'drd_hansen_q_binary_limb_v1')|| ...
            ~strcmp(retained.precision,precision)||double(retained.component_count)~=L||double(retained.order_N)~=N
        error('swe_field:PrecisionPayload','Q payload precision/order does not match preparation.');
    end
    m=double(retained.m_values(:));
elseif isstruct(model.Q)
    m=double(model.Q.m(:));
else
    q=model.Q;
    if size(q,1)~=2||size(q,2)~=2*N+1||size(q,3)~=N
        error('swe_field:PreparedModel','Expected dense Hansen Q or sparse-m coefficients.');
    end
    m=find(reshape(any(any(q~=0,1),3),[],1))-N-1;
end
if isempty(m),m=0;end
if any(~isfinite(m)|m~=fix(m)|abs(m)>N)||numel(unique(m))~=numel(m)
    error('swe_field:PreparedModes','Invalid or duplicate selected m.');
end
K=numel(m);
qr=zeros(2,K,N,L);qi=qr;qre=zeros(2,K,N,L,'int64');qie=qre;
if ~isempty(retained)
    for f=1:2
        source=retained.(sprintf('Q%d',f));
        for key={'real_limb','imag_limb','real_exponent2','imag_exponent2'}
            v=source.(key{1});
            if size(v,1)~=K||size(v,2)~=N||size(v,3)~=L
                error('swe_field:PrecisionPayload','Invalid sparse Q payload dimensions.');
            end
        end
        qr(f,:,:,:)=reshape(source.real_limb,[1 K N L]);
        qi(f,:,:,:)=reshape(source.imag_limb,[1 K N L]);
        qre(f,:,:,:)=reshape(source.real_exponent2,[1 K N L]);
        qie(f,:,:,:)=reshape(source.imag_exponent2,[1 K N L]);
    end
else
    for row=1:K
        values=complex(zeros(2,N));
        if isstruct(model.Q)
            source=find(double(model.Q.m)==m(row),1);
            if ~isempty(source)
                n=double(model.Q.start_degree(source)):double(model.Q.end_degree(source));
                slots=double(model.Q.offsets(source))+(1:numel(n));
                alpha=1./sqrt(2*pi*n.*(n+1));
                if m(row)>0,alpha=alpha.*(-1)^m(row);end
                values(1,n)=reshape(model.Q.q1_scaled(slots),1,[])./alpha;
                values(2,n)=reshape(model.Q.q2_scaled(slots),1,[])./alpha;
            end
        else
            values=reshape(model.Q(:,m(row)+N+1,:),2,N);
        end
        [r,re]=log2(real(values));[i,ie]=log2(imag(values));
        qr(:,row,:,1)=reshape(r,2,1,N);qi(:,row,:,1)=reshape(i,2,1,N);
        qre(:,row,:,1)=reshape(int64(re),2,1,N);qie(:,row,:,1)=reshape(int64(ie),2,1,N);
    end
end
if any(~isfinite(qr(:)))||any(~isfinite(qi(:)))
    error('swe_field:PrecisionPayload','Nonfinite Q components.');
end
state=struct('format_id','drd_swe_sparse_precision_cuda_v1','N',N,'precision',precision, ...
    'component_count',L,'variant',variant,'m',int32(m),'packed_real',qr,'packed_imag',qi, ...
    'packed_real_exponent',qre,'packed_imag_exponent',qie,'source_Q',model.Q,'source_Q_precision',retained);
info=struct('variant',variant,'N',N,'active_m_count',K,'precision',precision, ...
    'coefficient_bytes',32*numel(qr),'prepared_seconds',toc(started),'sparse_input_expanded',false);
file=option(options,'save_file','');
if ~isempty(file),prepared_state=state;save(char(file),'prepared_state','-mat');end
end

function value=option(s,key,fallback)
value=fallback;if isfield(s,key)&&~isempty(s.(key)),value=s.(key);end
end
