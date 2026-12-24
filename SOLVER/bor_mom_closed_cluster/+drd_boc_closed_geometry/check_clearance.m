function check_clearance(profiles,kind)
% Test surfaces of revolution in the common meridian plane; a pole is a point.
for i=1:numel(profiles)
 a=profiles{i};scale=max(1,max(abs(a(:))));tol=1e-12*scale;
 for j=i:numel(profiles)
  b=profiles{j};e=max(tol,1e-12*max(abs(b(:))));
  if i~=j && any(max(a,[],1)<min(b,[],1)-e | max(b,[],1)<min(a,[],1)-e),continue;end
  for k=1:size(a,1)-1
   p=a(k,:);q=a(k+1,:);lo=min(p,q)-e;hi=max(p,q)+e;
   cand=find(all(max(b(1:end-1,:),b(2:end,:))>=lo & min(b(1:end-1,:),b(2:end,:))<=hi,2));
   if i==j
    cand=cand(cand>k+1);
    if k==1 && norm(a(1,:)-a(end,:))<=e,cand=cand(cand~=size(a,1)-1);end
   end
   for h=cand(:).'
    u=b(h,:);v=b(h+1,:);ep=e*norm(q-p);eq=e*norm(v-u);
    d=[det2(q-p,u-p) det2(q-p,v-p)];f=[det2(v-u,p-u) det2(v-u,q-u)];
    if min(d)<=ep && max(d)>=-ep && min(f)<=eq && max(f)>=-eq
     error('BORCluster:Contact','Members %d/%d touch or intersect at meridian intervals %d/%d.',i,j,k,h);
    end
   end
  end
  if i~=j && strcmp(kind,'closed') && (inpolygon(a(1,1),a(1,2),b(:,1),b(:,2)) || inpolygon(b(1,1),b(1,2),a(:,1),a(:,2)))
    error('BORCluster:Overlap','One closed member lies inside another.');
  end
 end
end
end
function v=det2(a,b),v=a(1)*b(2)-a(2)*b(1);end
