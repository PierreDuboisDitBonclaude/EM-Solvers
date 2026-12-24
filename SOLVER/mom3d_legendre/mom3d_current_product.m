function y=mom3d_current_product(B,apply,C,x,k,factor)
% One Galerkin current product; an exactly zero current radiates exactly zero field.
if ~any(x),y=complex(zeros(size(x)));return;end
v=zeros(size(B{4},1),4);for d=1:4,v(:,d)=B{d}*x;end
f=apply(v);y=-B{4}.'*f(:,4)/k^2;for d=1:3,y=y+B{d}.'*f(:,d);end
y=factor*(y+C*x);
end
