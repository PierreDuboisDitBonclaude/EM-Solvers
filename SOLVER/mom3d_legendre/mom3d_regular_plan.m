function d=mom3d_regular_plan(P,T,k,sig,o,rule,local,block,floors)
% Test the actual uncompressed Galerkin blocks at q, q+2 and q+4. Shared by both solvers.
q=max(o.q,max(cellfun(@(p)p.p,P))+1);if nargin<9,floors=repmat(q,numel(P),2);end
[pairs,classes,allseen]=select_pairs(P,T,o,floors);
d=struct('accepted',false,'status','quadrature_limit','selected_order',NaN,'start_order',q,'last_order',q, ...
    'pairs',pairs,'pair_classes',classes,'all_pairs_checked',allseen,'target',o.regular_quadrature_target,'trials',[]);
if isempty(pairs)
    if allseen,d.accepted=true;d.status='no_regular_interactions';d.selected_order=q;
    else,d.status='no_regular_pairs_sampled';end
    return;
end
if max(max(floors(unique(pairs(:)),:)))+4>o.max_quadrature,return;end
first=blocks(q,0);second=blocks(q,2);
while q+4<=o.max_quadrature
    last=blocks(q,4);err=zeros(size(pairs,1),2);
    for j=1:size(pairs,1)
        den=norm(last{j},'fro');
        err(j,:)=[norm(first{j}-last{j},'fro'),norm(second{j}-last{j},'fro')]/max(den,realmin);
    end
    [worst,ix]=max(max(err,[],2));rec=struct('order',q,'reference_order',q+4,'relative_errors',err,'worst',worst,'worst_pair',pairs(ix,:));
    rec.worst_pair_uv=max(floors(pairs(ix,:),:),q);rec.worst_pair_reference_uv=rec.worst_pair_uv+4;
    if isempty(d.trials),d.trials=rec;else,d.trials(end+1)=rec;end
    d.last_order=q+4;
    if worst<=d.target,d.accepted=true;d.status='passed_sampled_regular_blocks';d.selected_order=q;return;end
    if all(floors(:)<=q),first=second;second=last;q=q+2;
    else,q=q+2;if q+4<=o.max_quadrature,first=blocks(q,0);second=blocks(q,2);end;end
end
    function A=blocks(n,increment)
        % Hold only three small sets of blocks. Evaluate patch clouds one pair at a time.
        nloc=cellfun(@(b)numel(b.id),T.loc);a=nloc(pairs(:,1));b=nloc(pairs(:,2));
        uv=max(floors,n)+increment;maxpts=max(prod(uv(unique(pairs(:)),:),2));
        bytes=48*sum(a(:).*b(:))+64*maxpts^2+320*maxpts*max(nloc);
        assert(bytes<.45*o.memory_limit_mb*2^20,'Regular block probes exceed RAM budget: reduce their count or raise the budget.');
        [sizes,~,ix]=unique(uv,'rows');rules=cell(size(sizes,1),3);
        for j0=1:size(sizes,1),[rules{j0,:}]=rule(sizes(j0,:));end
        A=cell(size(pairs,1),1);
        for i=1:numel(A)
            ij=pairs(i,:);x=local(P{ij(1)},T.loc{ij(1)},rules{ix(ij(1)),:});y=local(P{ij(2)},T.loc{ij(2)},rules{ix(ij(2)),:});
            A{i}=block(x,y,mom3d_green(x.x,y.x,k,sig,o),k);
        end
    end
end
function [pairs,classes,allseen]=select_pairs(P,T,o,floors)
n=numel(P);cap=o.regular_quadrature_probes;xyz=zeros(n,3);r=zeros(n,1);names=cell(n,1);
for e=1:n
    v=P{e}.ctrl;xyz(e,:)=mean(v);r(e)=max(sqrt(sum((v-xyz(e,:)).^2,2)));
    s=P{e}.owner;if ~ischar(s),s=num2str(s);end
    names{e}=sprintf('%s/g%d/p%d,%d/q%d,%d',s,P{e}.g,T.loc{e}.p_uv,floors(e,:));
end
[~,~,group]=unique(names);ng=max(group);vc=T.edges.vertex;
near_eps=64*eps(max([norm(max(xyz)-min(xyz))+2*max(r);abs(xyz(:))]));
allseen=n*(n-1)/2<=cap;
if allseen,anchors=1:n;
else
    gs=unique(round(linspace(1,ng,min(ng,cap))));anchors=[];
    for h=gs
        ids=find(group==h);[~,j]=max(r(ids));nn=min(numel(ids),max(2,ceil(cap/(3*numel(gs)))));
        anchors=[anchors ids(j) ids(unique(round(linspace(1,numel(ids),nn)))).']; %#ok<AGROW>
    end
    anchors=unique(anchors);
end
rows=zeros(0,6);span1=max(2,2*o.near_ratio);span2=max(6,6*o.near_ratio);
for a=anchors
    dist=sqrt(sum((xyz-xyz(a,:)).^2,2));sumrad=r+r(a);ratio=dist./sumrad;
    regular=(dist>o.near_ratio*sumrad+near_eps)&~any(ismember(vc,vc(a,:)),2);
    if allseen,regular(1:a)=false;end
    band=1+(ratio>=span1)+(ratio>=span2);key=group+(band-1)*ng;
    for c=reshape(unique(key(regular)),1,[])
        ids=find(regular&key==c);use=ids;
        if ~allseen
            [~,lo]=min(ratio(ids));[~,hi]=max(r(ids));randless=1+mod(17*a+13*c,numel(ids));
            use=unique(ids([lo hi randless]));
        end
        m=numel(use);aa=repmat(a,m,1);gg=group(aa);
        rows=[rows;min(aa,use) max(aa,use) min(gg,group(use)) max(gg,group(use)) band(use) -(r(aa)+r(use))]; %#ok<AGROW>
    end
end
if isempty(rows),pairs=zeros(0,2);classes=zeros(0,3);return;end
[~,ii]=unique(rows(:,1:2),'rows');rows=rows(ii,:);
[~,~,cls]=unique(rows(:,3:5),'rows');rank=zeros(size(cls));
for c=1:max(cls)
    ids=find(cls==c);[~,j]=sortrows(rows(ids,[6 1 2]));rank(ids(j))=(1:numel(ids)).';
end
[~,j]=sortrows([rank cls]);j=j(1:min(numel(j),cap));pairs=rows(j,1:2);classes=rows(j,3:5);
end
