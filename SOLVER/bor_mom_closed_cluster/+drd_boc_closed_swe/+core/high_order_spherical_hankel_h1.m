function varargout = high_order_spherical_hankel_h1(n, argument, options)
%HIGH_ORDER_SPHERICAL_HANKEL_H1 Stable outgoing spherical Hankel h_n^(1).
if nargin < 3, options = struct(); end
[varargout{1:nargout}] = drd_boc_closed_swe.core.high_order_spherical_radial( ...
    'h1', n, argument, options);
end
