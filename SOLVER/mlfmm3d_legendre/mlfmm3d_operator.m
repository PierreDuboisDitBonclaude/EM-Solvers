function [apply,d]=mlfmm3d_operator(X,k,sig,o,action)
% Interpolation-based Helmholtz FMM on an occupied adaptive Cartesian octree.
% One symmetric interaction list serves both source and receiving boxes.
if isfield(o,'translation_method')&&strcmp(o.translation_method,'plane_wave')&&~o.force_direct
    inspect=nargin==5;if inspect,assert(strcmp(action,'count_interactions'));end
    [apply,d]=mlfmm3d_wave_operator(X,k,sig,o,inspect);return
end
inspect=false;if nargin==5,assert(strcmp(action,'count_interactions'));inspect=true;end
for order=o.fmm_order:o.fmm_max_order
    [apply,d]=plan(X,k,sig,o,order,inspect);
    if inspect||~o.operator_probes||o.force_direct,break;end
    n=size(X,1);rows=unique(round(linspace(1,n,min(n,o.operator_probes))));
    % A rapidly varying load and a spatially coherent one probe different
    % cancellation patterns. Scale each by its own response, never by the other.
    v=[exp(1i*(1:n)'*sqrt(2))+0.37*exp(-1i*(1:n)'*sqrt(3)), ...
       exp(1i*k*((X-mean(X,1))*([1;2;3]/sqrt(14))))];y=apply(v);
    ref=probe(X,rows,v,k,sig,o);err=abs(y(rows,:)-ref);
    d.probe_relative_per_load=sqrt(sum(err.^2,1))./max(sqrt(sum(abs(ref).^2,1)),realmin);
    d.probe_relative=max(d.probe_relative_per_load);
    d.probe_xyz_m=X(rows,:);d.probe_error_over_peak=max(err./max(max(abs(ref),[],1),realmin),[],2);
    if isfield(d,'tree')
        % Follow the identical positive-side tie rule as the actual octree.
        hit=ones(numel(rows),1);for j=1:numel(rows)
            id=1;while any(d.tree.parent_id==id)
                oc=1+(X(rows(j),:)>d.tree.center_xyz_m(id,:))*[1;2;4];
                id=find(d.tree.parent_id==id & d.tree.octant==oc,1);
            end;hit(j)=id;
        end;d.probe_leaf_id=hit;
    end
    [d.probe_max_over_peak,j]=max(d.probe_error_over_peak);d.probe_worst_xyz_m=X(rows(j),:);
    check=max(d.probe_relative,d.probe_max_over_peak);
    if check<=o.operator_tolerance,break;end
    if order==o.fmm_max_order,error('MoM3D:Compression','Kernel probe (relative %.3g, worst over peak %.3g) exceeds %.3g at maximum order %d.',d.probe_relative,d.probe_max_over_peak,o.operator_tolerance,order);end
end
end
function y=probe(X,rows,v,k,sig,o)
y=complex(zeros(numel(rows),size(v,2)));for j=1:o.block_points:size(X,1)
    ix=j:min(size(X,1),j+o.block_points-1);y=y+mom3d_green(X(rows,:),X(ix,:),k,sig,o)*v(ix,:);
end
end
function [apply,d]=plan(X,k,sig,o,p,inspect)
lo=min(X);hi=max(X);cen=(hi+lo)/2;half=max(hi-lo)/2*(1+16*eps);n=size(X,1);
assert(half>0&&size(X,2)==3&&all(isfinite(X(:))));
d=struct('solver','interpolatory_multilevel_helmholtz','order',p,'points',n,'boxes',0,'leaves',0,'depth',0, ...
    'near_pairs',0,'far_pairs',0,'directional_pairs',0,'directional_states',0,'cached_bytes',0,'probe_relative',NaN,'probe_max_over_peak',NaN,'probe_worst_xyz_m',[]);
if o.force_direct,apply=@direct;if inspect,apply=[];end;d.solver='tiled_direct_matrix_free';return;end
l=p^3;budget=o.memory_limit_mb*2^20;
surf=isfield(o,'surface_hierarchy')&&o.surface_hierarchy;
phase_limit=0;if surf
    % First neglected term of the Chebyshev/Bessel envelope for exp(i*z*x).
    % Use only as a phase-rate indicator; independent Green probes remain necessary.
    z=linspace(0,p,257);tail=2*(z/2).^p/factorial(p)./(1-z/(2*(p+1)));
    phase_limit=z(find(tail<=o.operator_tolerance,1,'last'));d.phase_indicator_limit=phase_limit;
end
assert(64*l^2<budget*.4,'Interpolation order exceeds the RAM budget.');
nodes=cos(pi*(0:p-1)'/(p-1));[u,v,w]=ndgrid(nodes,nodes,nodes);grid=[u(:) v(:) w(:)];
bc=(-1).^(0:p-1);bc([1 end])=bc([1 end])/2;
tr=cell(8,1);bits=dec2bin(0:7,3)-'0';bits=fliplr(bits);
if ~inspect&&~surf,for octant=1:8,tr{octant}=weights((grid+2*bits(octant,:)-1)/2);end,end
b=struct('c',{},'h',{},'lev',{},'parent',{},'oct',{},'child',{},'ix',{},'W',{},'count',{});
root=build((1:n)',cen,half,0,0,0);nb=numel(b);leaves=find(arrayfun(@(s)isempty(s.child),b));
rank=l*ones(nb,1);anchor=vertcat(b.c);rbound=sqrt(3)*[b.h].';sk=cell(nb,1);Tchild=cell(nb,1);
if surf
    boundlo=zeros(nb,3);boundhi=boundlo;
    for bb=nb:-1:1
        kids=b(bb).child;
        if isempty(kids)
            cand=b(bb).ix;boundlo(bb,:)=min(X(cand,:),[],1);boundhi(bb,:)=max(X(cand,:),[],1);
        else
            cand=vertcat(sk{kids});boundlo(bb,:)=min(boundlo(kids,:),[],1);boundhi(bb,:)=max(boundhi(kids,:),[],1);
        end
        anchor(bb,:)=(boundlo(bb,:)+boundhi(bb,:))/2;rbound(bb)=norm(boundhi(bb,:)-boundlo(bb,:))/2;
        [sk{bb},ee]=mlfmm3d_surface_nodes(X,cand,anchor(bb,:),p);rank(bb)=numel(sk{bb});
        if ~inspect
            if isempty(kids),b(bb).W=ee;else,Tchild(kids)=mat2cell(ee,rank(kids),rank(bb));end
        end
    end
    d.solver='nested_surface_interpolatory_multilevel_helmholtz';d.rank_range=[min(rank),median(rank),max(rank)];
end
reserve=8*(8*l^2+n*l+24*l*nb+32*n);
assert(reserve<budget*.70,'Tree, expansions and leaf weights exceed configured RAM.');
cap=min(.25*budget,budget*.8-reserve);used=0;
bulk=~strcmp(o.backend,'mcode_serial');if surf,cap=0;end % Translated surface nodes are not a common Cartesian grid.
if inspect,cap=0;elseif bulk,cap=0;assert(exist('mlfmm3d_group_mex','file')==3,'Build the native MLFMM backend first.');end
near=zeros(256,3);far=zeros(256,3);nn=0;nf=0;nh=0;storeK={};keys=containers.Map('KeyType','char','ValueType','double');
hf=zeros(256,7);states=struct('box',{},'dir',{},'children',{},'phase',{},'gridphase',{});bins=cell(nb,1);
direct_cheaper=0;state_nodes=0;visit(root,root);d.cheaper_direct_candidates=direct_cheaper;
near=near(1:nn,:);far=far(1:nf,:);hf=hf(1:nh,:);
if ~isempty(states),[~,stateorder]=sort(arrayfun(@(s)b(s.box).lev,states));else,stateorder=[];end
d.boxes=nb;d.leaves=numel(leaves);d.depth=max([b.lev]);d.near_pairs=size(near,1);d.far_pairs=size(far,1)+size(hf,1);
d.directional_pairs=size(hf,1);d.directional_states=numel(states);d.cached_bytes=used;apply=@execute;
c=[b.count].';aa=near(:,1);zz=near(:,2);d.ordered_direct_point_pairs=sum(c(aa).*c(zz).*(1+(aa~=zz)));
if isfield(o,'retain_tree')&&o.retain_tree
    d.tree=struct('center_xyz_m',vertcat(b.c),'half_width_m',[b.h].','level',[b.lev].','parent_id',[b.parent].','octant',[b.oct].','occupancy',[b.count].','is_leaf',reshape(arrayfun(@(v)isempty(v.child),b),[],1));
end
if inspect
    d.ordered_far_equivalent_point_pairs=2*sum(c(far(:,1)).*c(far(:,2)))+2*sum(c(hf(:,1)).*c(hf(:,2)));
    assert(d.ordered_direct_point_pairs+d.ordered_far_equivalent_point_pairs==double(n)^2,'Box pairs do not partition the original operator.');
    d.ordered_far_interpolation_pairs=2*(sum(rank(far(:,1)).*rank(far(:,2)))+sum(rank(hf(:,1)).*rank(hf(:,2))));
    hs0=unique(hf(:,4:7));group_points=sum(c(unique(near(:,1:2))))+sum(rank(unique(far(:,1:2))))+sum(rank([states(hs0).box]));
    edcount=2*(nn+nf+nh)-sum(aa==zz);
    d.group_points=group_points;d.group_reserve_bytes=184*group_points+16*edcount;
    d.group_fits=bulk&&d.group_reserve_bytes<=budget*.3&&(~strcmp(o.backend,'cuda')||d.group_reserve_bytes<=o.gpu_limit_mb*2^20*.8);
    d.probed=false;apply=[];return
end
[states,send,receive,down,lowmask,lowids,lowleaves,uporder,downorder,leafwork,nup]=active_tree_work(b,states,far,hf,stateorder,leaves,l,budget);
ns=numel(states);d.low_active_boxes=numel(lowids);d.up_states=nup;d.down_states=nnz(down);d.leaf_batches=numel(leafwork);
batch=[];if bulk,batch=make_batch();bulk=~isempty(batch);end
d.grouped_backend=bulk;d.streamed_kernel_tiles=~bulk&&~strcmp(o.backend,'mcode_serial');
if bulk,d.cached_bytes=d.cached_bytes+batch.cached_bytes;end
    function y=direct(v0)
        y=complex(zeros(size(v0)));for ii=1:o.block_points:n,rr=ii:min(n,ii+o.block_points-1);y(rr,:)=probe(X,rr,v0,k,sig,o);end
    end
    function W=weights(z)
        basis=cell(1,3);
        for dim=1:3
            dif=z(:,dim)-nodes.';hit=abs(dif)<8*eps;dif(hit)=1;
            a=bc./dif;a=a./sum(a,2);r=find(any(hit,2));if ~isempty(r),a(r,:)=double(hit(r,:));end;basis{dim}=a;
        end
        nr=size(z,1);W=reshape(reshape(basis{1},nr,p,1,1).*reshape(basis{2},nr,1,p,1).*reshape(basis{3},nr,1,1,p),nr,l);
    end
    function id=build(ids,center,h,lev,parent,oct)
        id=numel(b)+1;b(id)=struct('c',center,'h',h,'lev',lev,'parent',parent,'oct',oct,'child',[],'ix',[],'W',[],'count',numel(ids));
        if numel(ids)<=o.leaf_points||lev>=o.tree_depth
            b(id).ix=ids;if ~inspect&&~surf,b(id).W=weights((X(ids,:)-center)/h);end;return;
        end
        codes=1+(X(ids,:)>center)*[1;2;4];ch=[];
        for oc=reshape(unique(codes),1,[])
            c0=center+(2*bits(oc,:)-1)*(h/2);next=build(ids(codes==oc),c0,h/2,lev+1,id,oc);ch(end+1)=next;
        end
        b(id).child=ch;
    end
    function xyz=points(id,isfar)
        if isfar,if surf,xyz=X(sk{id},:);else,xyz=b(id).c+b(id).h*grid;end;else,xyz=X(b(id).ix,:);end
    end
    function A=transfer(id)
        if surf,A=Tchild{id};else,A=tr{b(id).oct};end
    end
    function pack=make_batch()
        il=unique(near(:,1:2));lf=unique(far(:,1:2));hs=unique(hf(:,4:7));il=il(:);lf=lf(:);hs=hs(:);kinds=[ones(numel(il),1);2*ones(numel(lf),1);3*ones(numel(hs),1)];ids=[il;lf;hs];ng=numel(ids);
        m1=zeros(nb,1);m2=m1;m3=zeros(numel(states),1);m1(il)=1:numel(il);m2(lf)=numel(il)+(1:numel(lf));m3(hs)=numel(il)+numel(lf)+(1:numel(hs));
        ed=[m1(near(:,1)),m1(near(:,2));m2(far(:,1)),m2(far(:,2));m3(hf(:,4)),m3(hf(:,5));m3(hf(:,6)),m3(hf(:,7))];
        symn=size(near,1)+size(far,1);rev=ed(1:symn,[2 1]);ed=sortrows([ed;rev(rev(:,1)~=rev(:,2),:)],[1 2]);
        counts=[reshape([b(il).count],[],1);reshape(rank(lf),[],1);reshape(rank([states(hs).box]),[],1)];off=[0;cumsum(counts)];
        estimate=(184*off(end)+8*numel(ed));if estimate>budget*.3||(strcmp(o.backend,'cuda')&&estimate>o.gpu_limit_mb*2^20*.8),pack=[];return;end
        xyz=zeros(off(end),3);for gi=1:ng,tt=ids(gi);rr=off(gi)+1:off(gi+1);
            if kinds(gi)==3,xyz(rr,:)=points(states(tt).box,true);else,xyz(rr,:)=points(tt,kinds(gi)==2);end
        end
        ptr=[0;cumsum(accumarray(ed(:,1),1,[ng 1]))];dll='';if strcmp(o.backend,'cuda'),dll=fullfile(fileparts(mfilename('fullpath')),'mlfmm3d_cuda.dll');end
        pack=struct('xyz',xyz,'kinds',kinds,'ids',ids,'off',off,'g',int32(repelem((0:ng-1)',counts)),'o',int32(off),'ptr',int32(ptr),'adj',int32(ed(:,2)-1),'dll',dll,'cache_id',0,'cached_bytes',0);
        if surf
            pack.direct_ix=vertcat(b(il).ix);pack.regular=find(kinds==2);hg=find(kinds==3);
            pack.in=chunks(hg(send(ids(hg))));pack.out=chunks(hg(receive(ids(hg))));
        end
        if o.interaction_cache_mb>0
            assert(exist('mlfmm3d_cache_mex','file')==3,'Build the native FMM cache or explicitly set interaction_cache_mb=0.');
            lib='';if ~isempty(dll),lib=fullfile(fileparts(mfilename('fullpath')),'mlfmm3d_cache_cuda.dll');end
            mb=min(o.interaction_cache_mb,.18*o.memory_limit_mb);
            [pack.cache_id,pack.cached_bytes]=mlfmm3d_cache_mex('create',xyz,pack.g,pack.o,pack.ptr,pack.adj,k,sig,o.native_threads,o.gpu_limit_mb,mb,lib);
            pack.owner=cache_owner(pack.cache_id);
        end
        function work=chunks(groups)
            work=struct('state',{},'rows',{},'sizes',{},'phase',{});
            for start=1:512:numel(groups)
                g0=groups(start:min(start+511,end));sz=counts(g0);ss=ids(g0);
                vi=(1:sum(sz)).'+repelem(off(g0)-[0;cumsum(sz(1:end-1))],sz);
                work(end+1)=struct('state',ss,'rows',int32(vi),'sizes',sz,'phase',vertcat(states(ss).gridphase)); %#ok<AGROW>
            end
        end
    end
    function [y,low,hiLoc]=dispatch(v0,y,M,low,H,hiLoc)
        z=batch;v=complex(zeros(z.off(end),size(v0,2)));groups=1:numel(z.ids);
        if surf
            v(1:numel(z.direct_ix),:)=v0(z.direct_ix,:);groups=z.regular.';
            for t0=1:numel(z.in),u0=z.in(t0);v(u0.rows,:)=conj(u0.phase).*vertcat(H{u0.state});end
        end
        for gi=groups
            id=z.ids(gi);rr=z.off(gi)+1:z.off(gi+1);switch z.kinds(gi)
                case 1,v(rr,:)=v0(b(id).ix,:);case 2,v(rr,:)=M{id};case 3,if send(id),v(rr,:)=conj(states(id).gridphase).*H{id};end;end
        end
        if z.cache_id,r=mlfmm3d_cache_mex('apply',z.cache_id,v);
        else,r=mlfmm3d_group_mex(z.xyz,z.g,z.o,z.ptr,z.adj,v,k,sig,o.native_threads,o.gpu_limit_mb,z.dll);end
        if surf
            y(z.direct_ix,:)=r(1:numel(z.direct_ix),:);
            for t0=1:numel(z.out),u0=z.out(t0);hiLoc(u0.state)=mat2cell(u0.phase.*r(u0.rows,:),u0.sizes,size(v0,2));end
        end
        for gi=groups
            id=z.ids(gi);rr=z.off(gi)+1:z.off(gi+1);switch z.kinds(gi)
                case 1,y(b(id).ix,:)=r(rr,:);case 2,low{id}=r(rr,:);case 3,if receive(id),hiLoc{id}=states(id).gridphase.*r(rr,:);end;end
        end
    end
    function id=getstate(box,direction)
        % Coarsen the angular sampling as boxes become electrically smaller.
        a0=k*rbound(box);
        if a0<.8||~any(direction),bin=[0 0 0];dd=bin;else
            cones=ceil(2*a0);if surf,cones=max(1,ceil(a0));end
            bin=round(direction/max(abs(direction))*cones);dd=bin/norm(bin);
        end
        % Lookup is local to this box. The direction bins and visit order are unchanged.
        table=bins{box};if ~isempty(table)
            row=find(table(:,1)==bin(1)&table(:,2)==bin(2)&table(:,3)==bin(3),1);
            if ~isempty(row),id=table(row,4);return;end
        end
        id=numel(states)+1;bins{box}=[table;bin,id];state_nodes=state_nodes+rank(box);assert(reserve+used+160*state_nodes<budget*.88,'Directional states exceed RAM budget.');
        gph=[];if ~inspect
            if surf,gph=exp(1i*sig*k*((points(box,true)-anchor(box,:))*dd.'));else,gph=exp(1i*sig*k*b(box).h*(grid*dd.'));end
        end
        states(id)=struct('box',box,'dir',dd,'children',[],'phase',{{}},'gridphase',gph);
        ch=b(box).child;if isempty(ch)
            if ~inspect,states(id).phase={exp(1i*sig*k*((X(b(box).ix,:)-anchor(box,:))*dd.'))};end;return;
        end
        cs=zeros(size(ch));ph=cell(size(ch));
        for it=1:numel(ch)
            cc=ch(it);cs(it)=getstate(cc,dd);dc=states(cs(it)).dir;
            if ~inspect
                if surf,local_grid=points(cc,true)-anchor(cc,:);else,local_grid=b(cc).h*grid;end
                ph{it}=exp(1i*sig*k*((anchor(cc,:)-anchor(box,:))*dd.'+local_grid*(dd-dc).'));
            end
        end
        states(id).children=cs;states(id).phase=ph;
    end
    function visit(a,z)
        h1=b(a).h;h2=b(z).h;dist=norm(anchor(a,:)-anchor(z,:));
        rad=max(rbound(a),rbound(z));rs=rbound(a)+rbound(z);gap=dist-rs;lf=k*rad<=.65*p;
        curve=.42*p;if surf,lf=k*rad<=phase_limit;curve=phase_limit;end
        admissible=a~=z&&dist>o.separation*rs&&(lf||(o.directional&&k*rad^2/max(gap,eps)<=curve));
        worthwhile=b(a).count*b(z).count>=o.min_transfer_saving*rank(a)*rank(z)*(1+~lf);
        if admissible&&~worthwhile,direct_cheaper=direct_cheaper+1;end
        if admissible&&worthwhile
            % At equal levels translated box pairs share an identical matrix.
            id=0;if cap>0
                off=round((b(a).c-b(z).c)/min(h1,h2));key=sprintf('%d,%d,%d,%d,%d',b(a).lev,b(z).lev,off);
                if isKey(keys,key),id=keys(key);elseif used+16*l*l<=cap
                    storeK{end+1}=mom3d_green(points(a,true),points(z,true),k,sig,o);id=numel(storeK);keys(key)=id;used=used+16*l*l;
                end
            end
            if lf
                nf=nf+1;if nf>size(far,1),far(2*size(far,1),3)=0;end;far(nf,:)=[a,z,id];
            else
                d0=(anchor(a,:)-anchor(z,:))/dist;
                ia=getstate(a,d0);iz=getstate(z,d0);irz=getstate(z,-d0);ira=getstate(a,-d0);
                nh=nh+1;if nh>size(hf,1),hf(2*size(hf,1),7)=0;end;hf(nh,:)=[a,z,id,ia,iz,irz,ira];
            end
            return;
        end
        ca=b(a).child;cz=b(z).child;
        if isempty(ca)&&isempty(cz)
            id=0;bytes=16*numel(b(a).ix)*numel(b(z).ix);
            if used+bytes<=cap,storeK{end+1}=mom3d_green(points(a,false),points(z,false),k,sig,o);id=numel(storeK);used=used+bytes;end
            nn=nn+1;if nn>size(near,1),near(2*size(near,1),3)=0;end;near(nn,:)=[a,z,id];
        elseif a==z
            for i=1:numel(ca),for j=i:numel(ca),visit(ca(i),ca(j));end,end
        elseif ~isempty(ca)&&(isempty(cz)||h1>=h2)
            for i=ca,visit(i,z);end
        else
            for j=cz,visit(a,j);end
        end
        assert(48*(nn+nf)+112*nh<budget*.12,'Interaction lists exceed RAM budget.');
    end
    function y=execute(v0)
        nc=size(v0,2);y=complex(zeros(n,nc));M=cell(1,nb);L=M;
        for t=fliplr(lowids)
            ch=b(t).child;if isempty(ch),M{t}=b(t).W.'*v0(b(t).ix,:);else
                M{t}=complex(zeros(rank(t),nc));for s=ch,M{t}=M{t}+transfer(s).'*M{s};end
            end
            L{t}=complex(zeros(rank(t),nc));
        end
        for i=1:(~bulk)*size(far,1)
            a=far(i,1);z=far(i,2);id=far(i,3);
            if id,K=storeK{id};else,K=mom3d_green(points(a,true),points(z,true),k,sig,o);end
            L{a}=L{a}+K*M{z};L{z}=L{z}+K.'*M{a};
        end
        if ~isempty(hf)
            H=cell(1,ns);D=H;if surf
                st_rank=rank([states.box]);for r0=reshape(unique(st_rank),1,[]),D(down&reshape(st_rank==r0,1,[]))={complex(zeros(r0,nc))};end
            else,D(down)={complex(zeros(l,nc))};end
            for j=1:numel(leafwork)
                w=leafwork(j);ii=w.src;if isempty(ii),continue;end;bb=w.box;rr=b(bb).ix;nr=numel(rr);
                v=reshape(w.phase(:,ii),nr,1,[]).*v0(rr,:);
                H(w.ids(ii))=mat2cell(b(bb).W.'*reshape(v,nr,[]),rank(bb),repmat(nc,1,numel(ii)));
            end
            for id=uporder
                st=states(id);rc=st.children;z=complex(zeros(rank(st.box),nc));
                for j=1:numel(rc),child=states(rc(j)).box;z=z+transfer(child).'*(st.phase{j}.*H{rc(j)});end
                H{id}=z;
            end
            if bulk,[y,L,D]=dispatch(v0,y,M,L,H,D);end
            for i=1:(~bulk)*size(hf,1)
                pair=hf(i,:);if pair(3),K=storeK{pair(3)};else,K=mom3d_green(points(pair(1),true),points(pair(2),true),k,sig,o);end
                a=pair(4);z=pair(5);D{a}=D{a}+states(a).gridphase.*(K*(conj(states(z).gridphase).*H{z}));
                a=pair(6);z=pair(7);D{a}=D{a}+states(a).gridphase.*(K.'*(conj(states(z).gridphase).*H{z}));
            end
            for id=downorder
                st=states(id);rc=st.children;
                for j=1:numel(rc),cid=rc(j);cc=states(cid).box;D{cid}=D{cid}+conj(st.phase{j}).*(transfer(cc)*D{id});end
            end
            for j=1:numel(leafwork)
                w=leafwork(j);ii=w.dst;if isempty(ii),continue;end;bb=w.box;rr=b(bb).ix;nr=numel(rr);
                v=b(bb).W*[D{w.ids(ii)}];y(rr,:)=y(rr,:)+sum(reshape(v,nr,nc,[]).*reshape(conj(w.phase(:,ii)),nr,1,[]),3);
            end
        elseif bulk,[y,L,~]=dispatch(v0,y,M,L,{},{});
        end
        for t=lowids
            par=b(t).parent;if par&&lowmask(par),L{t}=L{t}+transfer(t)*L{par};end
        end
        for t=lowleaves,y(b(t).ix,:)=y(b(t).ix,:)+b(t).W*L{t};end
        for i=1:(~bulk)*size(near,1)
            a=near(i,1);z=near(i,2);id=near(i,3);ra=b(a).ix;rz=b(z).ix;
            if id,K=storeK{id};else,K=mom3d_green(X(ra,:),X(rz,:),k,sig,o);end
            y(ra,:)=y(ra,:)+K*v0(rz,:);if a~=z,y(rz,:)=y(rz,:)+K.'*v0(ra,:);end
        end
    end
end
function [states,send,receive,down,lowmask,lowids,lowleaves,uporder,downorder,leafwork,nup]=active_tree_work(b,states,far,hf,stateorder,leaves,l,budget)
nb=numel(b);
lowmask=false(1,nb);lowmask(far(:,1:2))=true;
for id=2:nb,lowmask(id)=lowmask(id)||lowmask(b(id).parent);end
lowids=find(lowmask);lowleaves=leaves(lowmask(leaves));
ns=numel(states);send=false(1,ns);receive=send;
send(hf(:,[5 7]))=true;receive(hf(:,[4 6]))=true;up=send;down=receive;
for id=stateorder
    ch=states(id).children;if up(id),up(ch)=true;end;if down(id),down(ch)=true;end
end
internal=~cellfun(@isempty,{states.children});
uporder=fliplr(stateorder(up(stateorder)&internal(stateorder)));
downorder=stateorder(down(stateorder)&internal(stateorder));
leafwork=struct('box',{},'ids',{},'phase',{},'src',{},'dst',{});
if ns
    % The point interpolation is shared by all directions of one leaf.
    % Bound temporaries for four complex columns separately from the tree.
    terminal=find(~internal);[boxid,idx]=sort([states(terminal).box]);terminal=terminal(idx);
    starts=[1 find(diff(boxid))+1 numel(boxid)+1];scratch=min(8*2^20,.004*budget);
    for j=1:numel(starts)-1
        id=boxid(starts(j));step=max(1,floor(scratch/(256*max(l,b(id).count))));
        for at=starts(j):step:starts(j+1)-1
            ix=terminal(at:min(at+step-1,starts(j+1)-1));ph=cell(1,numel(ix));
            for h=1:numel(ix),ph{h}=states(ix(h)).phase{1};states(ix(h)).phase={};end
            leafwork(end+1)=struct('box',id,'ids',ix,'phase',[ph{:}],'src',find(up(ix)),'dst',find(down(ix))); %#ok<AGROW>
        end
    end
end
nup=nnz(up);
end
function token=cache_owner(id)
token=onCleanup(@()mlfmm3d_cache_mex('drop',id));
end
