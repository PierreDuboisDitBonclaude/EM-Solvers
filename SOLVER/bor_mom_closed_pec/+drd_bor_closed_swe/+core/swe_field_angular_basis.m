function [P, D, V] = swe_field_angular_basis(N, theta)
%SWE_FIELD_ANGULAR_BASIS Mandatory high-order Hansen angular basis.
[P, D, V] = drd_bor_closed_swe.core.high_order_associated_legendre(-N:N, 1:N, theta);
end
