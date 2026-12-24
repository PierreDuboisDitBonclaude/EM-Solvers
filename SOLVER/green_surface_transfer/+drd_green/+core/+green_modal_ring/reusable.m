function [E,H,info]=reusable(src,dst,p,o,m,C)
% One in-process dyadic operator. The incident current is deliberately not a key.
% Columns: [Jrho(:); Jphi(:); Jz(:)]. Rows: (rho,phi,z) on target rings.
persistent cached
if nargin==0,cached=[];E=[];H=[];info=[];return;end
ns=src.ring_count;nt=dst.ring_count;nm=numel(m);
fields=double(o.calculate_electric)+double(o.calculate_magnetic);
budget=256;if isfield(o,'operator_memory_mb'),budget=o.operator_memory_mb;end
assert(isnumeric(budget)&&isscalar(budget)&&isfinite(budget)&&budget>0,'Invalid operator_memory_mb.');
key=struct('source',src.x_global,'weights',src.integration_weight,'ring',src.radial_index, ...
    'target',dst.x_global,'target_ring',dst.radial_index,'origin',o.axis_origin,'rotation',o.axis_rotation, ...
    'phys',p,'m',m,'E',o.calculate_electric,'H',o.calculate_magnetic,'precision',o.precision,'backend',o.backend);
meta=whos('key');
bytes=16*9*ns*nt*nm*fields+meta.bytes;
assert(bytes<=budget*2^20,'Green:OperatorBudget', ...
    'Operator requires %.2f MiB (budget %.2f). Increase operator_memory_mb or disable reuse.',bytes/2^20,budget);
hit=~isempty(cached)&&isequaln(cached.key,key);
clock=tic;
if ~hit
    cached=[];
    A=complex(zeros(3*nt*fields,3*ns,nm));
    [~,order]=sort(src.radial_index);
    start=1;
    % One source ring at a time; bound scratch independently of resident storage.
    for j=1:ns
        n=src.points_per_ring(j);
        rows=order(start:start+n-1);start=start+n;
        [phi,idx]=sort(src.phi(rows));rows=rows(idx);
        block=max(1,floor(16*2^20/(n*512)));
        for first=1:block:nt
            t=first:min(first+block-1,nt);
            x=dst.x_local(dst.first_index(t),:);
            alpha=dst.first_phi(t);
            % Relative azimuth measured from each target meridian.
            angle=phi.'-alpha;
            c=cos(angle);s=sin(angle);
            r=src.rho(rows).';
            D={hypot(x(:,1),x(:,2))-r.*c,-r.*s,x(:,3)-src.x_local(rows,3).'};
            d=sqrt(D{1}.^2+D{2}.^2+D{3}.^2);
            assert(all(d(:)>0),'Green:CoincidentPoints','Source and target must not coincide.');
            G=exp(-1i*p.k*d).*(src.integration_weight(rows).'./(4*pi))./d;
            grad=-G.*(1+1i*p.k*d)./d.^2;
            if o.calculate_electric
                scale=-1i*2*pi*p.f*p.mu_0;
                iso=scale*(G+grad/p.k^2);
                radial=scale*(G.*(2+2i*p.k*d-(p.k*d).^2)./d.^2-grad)./(p.k*d).^2;
            end
            % DFT of the dyadic columns, including nonzero first azimuths.
            phase=n*exp(1i*(phi(1)-alpha)*m);
            bins=mod(m,n)+1;
            basis={c,-s,0;s,c,0;0,0,1};
            for col=1:3
                if o.calculate_electric
                    dotD=D{1}.*basis{1,col}+D{2}.*basis{2,col}+D{3}.*basis{3,col};
                end
                for a=1:3
                    b=mod(a,3)+1;h=mod(a+1,3)+1;
                    if o.calculate_magnetic
                        v=grad.*(D{b}.*basis{h,col}-D{h}.*basis{b,col});
                        spec=ifft(v,[],2);
                        A(t+nt*(a-1),j+(col-1)*ns,:)=reshape(spec(:,bins).*phase,[],1,nm);
                    end
                    if o.calculate_electric
                        v=iso.*basis{a,col}+radial.*D{a}.*dotD;
                        spec=ifft(v,[],2);
                        A(t+nt*(a-1+3*o.calculate_magnetic),j+(col-1)*ns,:)=reshape(spec(:,bins).*phase,[],1,nm);
                    end
                end
            end
        end
    end
    cached=struct('key',key,'A',A);
end
setup=toc(clock);clock=tic;
E=[];H=[];
if o.calculate_magnetic,H=complex(zeros(nt,3,nm));end
if o.calculate_electric,E=complex(zeros(nt,3,nm));end
for j=1:nm
    v=cached.A(:,:,j)*reshape(C(:,:,j),[],1);
    if o.calculate_magnetic,H(:,:,j)=reshape(v(1:3*nt),nt,3);end
    if o.calculate_electric,E(:,:,j)=reshape(v(end-3*nt+1:end),nt,3);end
end
info=struct('cache_hit',hit,'resident_bytes_estimate',bytes,'setup_seconds',setup, ...
    'apply_seconds',toc(clock),'method','dyadic_fft_cpu','precision','fp64_compat');
end
