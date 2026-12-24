function [P, D, V] = imported_swe_angular_basis(N, theta)
%IMPORTED_SWE_ANGULAR_BASIS Mandatory high-order Hansen basis.
[P, D, V] = drd_import.core.high_order_associated_legendre(-N:N, 1:N, theta);
end
