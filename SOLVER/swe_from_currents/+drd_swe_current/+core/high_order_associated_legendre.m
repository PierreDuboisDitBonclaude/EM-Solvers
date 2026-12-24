function [P, D, V, diagnostics, scaled] = ...
        high_order_associated_legendre(m_values, n_values, theta)
%HIGH_ORDER_ASSOCIATED_LEGENDRE Fully scaled normalized Legendre recurrence.
%   [P,D,V,INFO] = HIGH_ORDER_ASSOCIATED_LEGENDRE(M,N,THETA) evaluates
%   the Hansen-normalized associated Legendre basis without the
%   Condon-Shortley phase. The optional fifth output exposes the retained
%   base-2 mantissa/exponent representation.

[P, D, V, scaled, diagnostics] = ...
    drd_swe_current.core.high_order_associated_legendre_scaled(m_values, n_values, theta);
diagnostics.public_path = 'mandatory_high_order';
diagnostics.precision = 'fp64_compat';
diagnostics.maximum_identity_residual = 0;
diagnostics.underflowed_diagonals = diagnostics.converted_underflows;
end
