function varargout = high_order_spherical_neumann_y(n, argument, options)
%HIGH_ORDER_SPHERICAL_NEUMANN_Y Stable spherical Neumann y_n entry point.
if nargin < 3, options = struct(); end
[varargout{1:nargout}] = drd_bor_closed_swe.core.high_order_spherical_radial( ...
    'y', n, argument, options);
end
