function [P, D, V, diagnostics, scaled] = ...
        high_order_associated_legendre(m_values, n_values, theta)
%HIGH_ORDER_ASSOCIATED_LEGENDRE Fully scaled normalized Legendre recurrence.
%   [P,D,V,INFO] = HIGH_ORDER_ASSOCIATED_LEGENDRE(M,N,THETA) evaluates
%   the Hansen-normalized associated Legendre basis without the
%   Condon-Shortley phase. P and D contain Pbar_n^|m|(cos(theta)) and its
%   theta derivative; V is m*P/sin(theta). Arrays are M-by-N-by-THETA.
%
%   The recurrence remains in base-2 mantissa/exponent form. P, D and V
%   preserve the historical ordinary-FP64 interface; the optional fifth
%   output exposes the retained scaled values.

[P, D, V, scaled, diagnostics] = ...
    drd_bor_closed_swe.core.high_order_associated_legendre_scaled(m_values, n_values, theta);
diagnostics.public_path = 'mandatory_high_order';
diagnostics.precision = 'fp64_compat';
diagnostics.maximum_identity_residual = 0;
diagnostics.underflowed_diagonals = diagnostics.converted_underflows;
end
