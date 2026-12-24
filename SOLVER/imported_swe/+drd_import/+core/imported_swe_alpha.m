function alpha = imported_swe_alpha(N)
%IMPORTED_SWE_ALPHA Hansen power-normalization factor.
m = (-N:N).';
n = 1:N;
alpha = ones(2*N + 1, 1)*(1./sqrt(2*pi*n.*(n + 1)));
positive = m > 0;
alpha(positive, :) = bsxfun(@times, ...
    alpha(positive, :), (-1).^m(positive));
end
