function [P, D, V] = swe_from_currents_angular_basis(N, theta)
%SWE_FROM_CURRENTS_ANGULAR_BASIS Mandatory high-order Hansen basis.
[P, D, V] = drd_swe_current.core.high_order_associated_legendre(-N:N, 1:N, theta);
end
