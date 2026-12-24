function [P, D, V] = local_spherical_angular_basis(N, theta)
%LOCAL_SPHERICAL_ANGULAR_BASIS Mandatory high-order Hansen basis.
[P, D, V] = drd_local.core.high_order_associated_legendre(-N:N, 1:N, theta);
end
