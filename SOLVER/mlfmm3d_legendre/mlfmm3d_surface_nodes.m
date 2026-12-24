function [ids,E]=mlfmm3d_surface_nodes(X,ids,centre,p)
% Nested physical interpolation nodes; interpolate polynomials on the occupied support.
% Column-pivoted QR on the transposed samples selects actual points, not fictitious metal.
if numel(ids)==1,E=1;return;end
Y=X(ids,:)-centre;h=max(abs(Y(:)));if h==0,ids=ids(1);E=ones(size(Y,1),1);return;end
Y=Y/h;nr=size(Y,1);a=ones(nr,p,3);a(:,2,:)=reshape(Y,nr,1,3);
for j=3:p,a(:,j,:)=2*reshape(Y,nr,1,3).*a(:,j-1,:)-a(:,j-2,:);end
m=p*(p+1)*(p+2)/6;W=zeros(m,nr);j=0;
for i=1:p,for t=1:p+1-i,for s=1:p+2-i-t
    j=j+1;W(j,:)=(a(:,i,1).*a(:,t,2).*a(:,s,3)).';
end,end,end
[~,R,piv]=qr(W,0);if ~isvector(piv),[~,piv]=max(piv,[],1);end
% The ID truncation is much tighter than the Green approximation; this is not a field-error claim.
dd=abs(diag(R));r=max(1,sum(dd>2e-12*dd(1)));piv=piv(:);
if r==nr,E=eye(nr);return;end
E=zeros(nr,r);E(piv(1:r),:)=eye(r);E(piv(r+1:end),:)=(R(1:r,1:r)\R(1:r,r+1:end)).';
ids=ids(piv(1:r));
end
