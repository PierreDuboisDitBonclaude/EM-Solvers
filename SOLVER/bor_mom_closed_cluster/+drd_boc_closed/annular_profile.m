function [contour,source_interval]=annular_profile(front,options)
% Front meridian is measured at the reflecting surface, not at mid-thickness.
scale=max(1,max(abs(front(:))));tol=1e-12*scale;
source_interval=(1:size(front,1)-1).';
if norm(front(end,:)-front(1,:))<=tol
    contour=front;contour(end,:)=contour(1,:);check_simple(contour,tol);
    if isfield(options,'meridian_segment_count') && options.meridian_segment_count~=size(front,1)-1
        contour=resample_loop(contour,options.meridian_segment_count);source_interval=[];
    end
else
if all(diff(front(:,1))<0),front=flipud(front);source_interval=flipud(source_interval);end
    if any(diff(front(:,1))<=0),error('BOR:Annulus','An annular front must have increasing radius or be a closed loop.');end
    t=options.closed_thickness_m;sgn=options.closed_offset_sign;
    if ~(isscalar(t)&&isfinite(t)&&t>0&&isscalar(sgn)&&ismember(sgn,[-1 1])),error('BOR:Thickness','Expected positive thickness and offset sign +/-1.');end
    arc=[0;cumsum(hypot(diff(front(:,1)),diff(front(:,2))))];
    % Exact endpoint slopes for a quadratic sag (one-sided at either rim).
    r=front(:,1);z=front(:,2);d=diff(z)./diff(r);s=[d(1);d];
    if numel(r)>2
        h=diff(r);dd=diff(d)./(h(1:end-1)+h(2:end));
        s(2:end-1)=d(1:end-1)+h(1:end-1).*dd;
        s(1)=d(1)-h(1)*dd(1);s(end)=d(end)+h(end)*dd(end);
    end
    normals=[s,-ones(size(s))]./hypot(s,1);
    back=front+sgn*t*normals;
    if any(diff(back(:,1))<=0),error('BOR:Thickness','Offset folds the back surface.');end
    source_interval=[source_interval;0;flipud(source_interval);0];
    if isfield(options,'meridian_segment_count')
        n=options.meridian_segment_count;source_interval=[];
        if n<4,error('BOR:Resolution','A closed annulus needs at least four meridian intervals.');end
        nf=max(1,round((n-2)/2));nb=n-2-nf;
        front=sample(front,arc,nf);back=sample(back,[0;cumsum(hypot(diff(back(:,1)),diff(back(:,2))))],nb);
    end
    contour=[front;flipud(back);front(1,:)];
end
if any(contour(:,1)<=tol)||size(contour,1)<4,error('BOR:Annulus','Closure must leave a clear central bore.');end
if any(hypot(diff(contour(:,1)),diff(contour(:,2)))<=tol),error('BOR:Annulus','Zero-length meridian interval.');end
check_simple(contour,tol);
% Clockwise contour gives outward face normals for the solver's triangle order.
if sum(contour(1:end-1,1).*diff(contour(:,2))-contour(1:end-1,2).*diff(contour(:,1)))>0
    contour=flipud(contour);source_interval=flipud(source_interval);
end
end
function q=resample_loop(p,n)
assert(isscalar(n)&&isfinite(n)&&n==fix(n)&&n>=3,'Invalid closed meridian interval count.');
d=diff(p);a=hypot(d(:,1),d(:,2));u=d./a;turn=sum(u.*u([end 1:end-1],:),2);
% Keep sharp rims exact. Distribute the other samples by true arc length.
cut=unique([1;find(turn<cos(pi/6));size(p,1)]);arc=[0;cumsum(a)];lengths=diff(arc(cut));
assert(n>=numel(lengths),'Too few meridian intervals to preserve all corners.');
exact=(n-numel(lengths))*lengths/sum(lengths);nseg=1+floor(exact);
[~,rank]=sort(exact-floor(exact),'descend');missing=n-sum(nseg);nseg(rank(1:missing))=nseg(rank(1:missing))+1;
q=p(1,:);
for i=1:numel(nseg)
 rows=cut(i):cut(i+1);part=sample(p(rows,:),arc(rows)-arc(rows(1)),nseg(i));q=[q;part(2:end,:)]; %#ok<AGROW>
end
end
function check_simple(p,tol)
a=p(1:end-1,:);b=p(2:end,:);d=b-a;n=size(a,1);
for i=1:n
 j=find((1:n)'>i+1 & all(max(a,b)>=min(a(i,:),b(i,:))-tol & min(a,b)<=max(a(i,:),b(i,:))+tol,2));
 if i==1,j(j==n)=[];end
 if isempty(j),continue;end
 side=@(x,y)x(:,1).*y(:,2)-x(:,2).*y(:,1);
 x=side(d(i,:),a(j,:)-a(i,:));y=side(d(i,:),b(j,:)-a(i,:));
 u=side(d(j,:),a(i,:)-a(j,:));v=side(d(j,:),b(i,:)-a(j,:));
 e=tol*norm(d(i,:));h=tol*hypot(d(j,1),d(j,2));
 assert(~any(min(x,y)<=e & max(x,y)>=-e & min(u,v)<=h & max(u,v)>=-h),'Self-intersecting closed meridian.');
end
end
function p=sample(p,arc,n)
ends=p([1 end],:);q=linspace(0,arc(end),n+1)';p=interp1(arc,p,q,'linear');p([1 end],:)=ends;
end
