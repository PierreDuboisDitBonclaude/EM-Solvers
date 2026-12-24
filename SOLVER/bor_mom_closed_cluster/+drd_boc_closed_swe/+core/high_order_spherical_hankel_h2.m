function varargout = high_order_spherical_hankel_h2(n, argument, options)
%HIGH_ORDER_SPHERICAL_HANKEL_H2 Stable incoming spherical Hankel h_n^(2).
if nargin < 3, options = struct(); end
[varargout{1:nargout}] = drd_boc_closed_swe.core.high_order_spherical_radial( ...
    'h2', n, argument, options);
end
