function [value, underflow_count] = precision_round_fp64(p)
%PRECISION_ROUND_FP64 Round a validated limb/exponent payload once, ties to even.
% Exact base-2^26 integer bins retain all supplied limbs, including cancellation
% and distant sticky bits. No native library, path change, or precision cutoff.
[r, ur] = real_part(p.real_components, p.real_exponent2);
[i, ui] = real_part(p.imag_components, p.imag_exponent2);
if any(~isfinite(r)) || any(~isfinite(i))
    error('farfield_from_currents:FP64Overflow', ...
        'An input is outside the finite FP64 range after rounding; NUFFT was not called.');
end
value = reshape(complex(r,i), p.value_size);
underflow_count = ur + ui;
end

function [result, underflows] = real_part(c, e)
result = zeros(size(c,1),1); underflows = 0;
% A single FP64 mantissa needs no accumulator, only one binary rescaling.
if size(c,2)==1
    result=c; use=c~=0 & e~=0;
    if any(use)
        [m,ex]=log2(abs(c(use))); ex=ex+e(use);
        result(use)=sign(c(use)).*pow2(m,ex);
        tiny=isfinite(result(use)) & abs(result(use))<realmin;
        [actual_m,actual_e]=log2(abs(result(use)));
        underflows=sum(tiny & (actual_m~=m | actual_e~=ex));
    end
    return;
end
assert(size(c,2) < 2^20, 'farfield_from_currents:Components', 'Too many precision components.');
for first = 1:256:size(c,1)
    rows = first:min(first+255,size(c,1));
    [result(rows), count] = round_block(c(rows,:),e(rows,:));
    underflows = underflows + count;
end
end

function [result, underflows] = round_block(c, e)
base = 2^26; nr = size(c,1);
result = zeros(nr,1); underflows = 0;
[row, ~, term] = find(c);
if isempty(term), return; end
row=row(:); term=term(:); selected_exponent=e(c~=0);
[mantissa, exponent] = log2(abs(term));
integer = mantissa * 2^53;
low_bit = exponent + selected_exponent(:) - 53;
position = floor(low_bit/26); shift = low_bit - 26*position;
a = pow2(mod(integer,base),shift);
b = pow2(floor(integer/base),shift);
digits = [mod(a,base); floor(a/base)+mod(b,base); floor(b/base)];
[positions, ~, column] = unique([position;position+1;position+2]);
bins = full(sparse(repmat(row,3,1),column, ...
    digits.*repmat(sign(term),3,1),nr,numel(positions)));
% First use signed digits: carries terminate even across enormous exponent gaps.
k = 1;
while k <= numel(positions)
    carry = fix(bins(:,k)/base);
    bins(:,k) = bins(:,k)-carry*base;
    if any(carry)
        if k < numel(positions) && positions(k+1)==positions(k)+1
            bins(:,k+1) = bins(:,k+1)+carry;
        else
            bins = [bins(:,1:k),carry,bins(:,k+1:end)]; %#ok<AGROW>
            positions = [positions(1:k);positions(k)+1;positions(k+1:end)]; %#ok<AGROW>
        end
    end
    k = k+1;
end
sgn = zeros(nr,1);
for k = numel(positions):-1:1
    use = sgn==0 & bins(:,k)~=0;
    sgn(use) = sign(bins(use,k));
end
bins = bsxfun(@times,bins,sgn);
carry = zeros(nr,1); gaps = false(size(bins)); top = -Inf(nr,1);
% Convert to magnitude digits. Borrowed gaps are stored as runs, not huge arrays.
for k = 1:numel(positions)
    digit = bins(:,k)+carry; carry = floor(digit/base);
    bins(:,k) = digit-carry*base;
    use = bins(:,k)~=0;
    [~, ex] = log2(bins(use,k)); top(use) = 26*positions(k)+ex-1;
    if k<numel(positions) && positions(k+1)>positions(k)+1
        gaps(:,k) = carry<0;
        top(carry<0) = 26*positions(k+1)-1;
    end
end
assert(~any(carry), 'farfield_from_currents:Rounding', 'Unexpected final rounding carry.');
valid = sgn~=0 & top<=1023;
unit = max(top-52,-1074);
whole = zeros(nr,1); guard = false(nr,1); sticky = guard;
for k = 1:numel(positions)
    digit = bins(:,k); shift = 26*positions(k)-unit;
    use = valid & digit~=0;
    whole(use) = whole(use)+floor(pow2(digit(use),shift(use)));
    middle = use & shift<0 & shift>=-26;
    if any(middle)
        guard(middle) = guard(middle) | mod(floor(pow2(digit(middle),shift(middle)+1)),2)~=0;
        sticky(middle) = sticky(middle) | mod(digit(middle),pow2(ones(sum(middle),1),-shift(middle)-1))~=0;
    end
    sticky(use & shift < -26) = true;
    if k < numel(positions) && any(gaps(:,k))
        use = valid & gaps(:,k);
        lo = 26*(positions(k)+1); hi = 26*positions(k+1)-1;
        start = max(unit,lo);
        take = use & start<=hi;
        if any(take)
            whole(take) = whole(take) + pow2(ones(sum(take),1),hi-unit(take)+1) ...
                - pow2(ones(sum(take),1),start(take)-unit(take));
        end
        guard(use) = guard(use) | (lo<=unit(use)-1 & hi>=unit(use)-1);
        sticky(use) = sticky(use) | lo<unit(use)-1;
    end
end
whole = whole+double(guard & (sticky | mod(whole,2)~=0));
result(valid) = sgn(valid).*pow2(whole(valid),unit(valid));
result(sgn~=0 & top>1023) = sgn(sgn~=0 & top>1023).*Inf;
underflows = sum(valid & top < -1022 & (guard | sticky));
end
