function alpha = swe_from_currents_alpha(N)
%ALPHA Hansen power-normalization factor matching legacy ALPHA.m.

m = (-N:N).';
n = 1:N;
alpha = ones(2*N+1, 1) * (1./sqrt(2*pi*n.*(n+1)));
positive = (m > 0);
alpha(positive,:) = bsxfun(@times, alpha(positive,:), (-1).^m(positive));
end
