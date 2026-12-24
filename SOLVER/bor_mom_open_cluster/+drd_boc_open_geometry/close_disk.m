function q=close_disk(p,o)
% Dense cluster path: close a front-only disk without changing the single solver.
t=.002;sgn=-1;if isfield(o,'closed_thickness_m'),t=o.closed_thickness_m;end
if isfield(o,'closed_offset_sign'),sgn=o.closed_offset_sign;end
assert(isfinite(t)&&t>0&&ismember(sgn,[-1 1]),'Invalid shell thickness/direction.');
d=diff(p);v=[d(1,:);p(3:end,:)-p(1:end-2,:);d(end,:)];v=v./hypot(v(:,1),v(:,2));
b=p+sgn*t*[v(:,2),-v(:,1)];b(1,1)=0;
assert(all(b(2:end,1)>0),'Offset collapsed onto the axis.');q=[p;flipud(b)];
end
