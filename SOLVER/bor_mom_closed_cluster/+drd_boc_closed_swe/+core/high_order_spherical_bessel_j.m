function varargout = high_order_spherical_bessel_j(n, argument, options)
%HIGH_ORDER_SPHERICAL_BESSEL_J Stable spherical Bessel j_n entry point.
if nargin < 3, options = struct(); end
[varargout{1:nargout}] = drd_boc_closed_swe.core.high_order_spherical_radial( ...
    'j', n, argument, options);
end
