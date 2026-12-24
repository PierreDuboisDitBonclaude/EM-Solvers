function [Q, detail] = imported_swe_expansion_core( ...
        field, grid, radius_m, phys, options)
%IMPORTED_SWE_EXPANSION_CORE Serial scaled/DD/QD sphere analysis.
[limbs, bits, precision] = precision_layout(options);
[boundary,radius_m] = drd_import.core.imported_swe_precision_inputs(field,grid,radius_m,phys,options);
[phys,physical_values] = physical_core(boundary,limbs);
pm=zeros(8,1,limbs);pe=zeros(8,1,limbs);
for k=1:8
    pm(k,1,:)=reshape(physical_values{k}.m,1,1,limbs);
    pe(k,1,:)=physical_values{k}.e;
end
for name = {'E_r','E_theta','E_phi'}
    field.(name{1}) = drd_import.core.imported_swe_field_payload('pack', field, name{1}, options);
end
[field,grid] = sampling_core(field,grid,limbs,boundary);
N = double(grid.N);
active_m = reshape(double(grid.active_m), 1, []);
farfield = isinf(radius_m);
[radial, radial_two, argument] = radial_functions( ...
    N, radius_m, phys, limbs, bits, farfield);

mode_count = numel(active_m);
Q = complex(zeros(2, 2*N + 1, N));
Q1_values = cell(mode_count, N);
Q2_values = cell(mode_count, N);
started = tic;
for mode_index = 1:mode_count
    output_m = active_m(mode_index);
    [first, second] = analyze_mode(output_m, field, grid, radial, ...
        radial_two, argument, phys, limbs, farfield);
    row = output_m + N + 1;
    for n = 1:N
        Q1_values{mode_index, n} = first{n};
        Q2_values{mode_index, n} = second{n};
        Q(1, row, n) = capprox(first{n});
        Q(2, row, n) = capprox(second{n});
    end
end

detail = struct( ...
    'implementation', 'serial_mcode_expansion_full_sphere_analysis', ...
    'backend', 'serial_mcode', 'precision', precision, ...
    'precision_bits', bits, 'component_count', limbs, ...
    'point_count', double(grid.ps)*double(grid.ts), ...
    'mode_count', mode_count, 'elapsed_seconds', toc(started), ...
    'mantissa_exponent_propagated', true, ...
    'phys_precision',drd_import.core.imported_swe_precision_physics(pm,pe), ...
    'parallel_execution', false, 'interpolation_used', false, ...
    'radial_source', 'integrated_high_order_expansion_radial', ...
    'Q_precision', precision_payload( ...
        Q1_values, Q2_values, active_m, N, limbs, precision, bits));
end

function [limbs, bits, precision] = precision_layout(options)
precision = lower(strtrim(char(options.precision)));
switch precision
    case 'fp64_scaled'
        limbs = 1; bits = 53;
    case 'double_double'
        limbs = 2; bits = 106;
    case 'quad_double'
        limbs = 4; bits = 212;
    otherwise
        error('imported_swe:ExpansionPrecision', ...
            'Serial expansion analysis does not support %s.', precision);
end
end

function [first, second] = analyze_mode(output_m, field, grid, radial, ...
        radial_two, argument, phys, limbs, farfield)
N = double(grid.N);
analysis_m = -output_m;
absolute_m = abs(analysis_m);
[C_r, C_theta, C_phi] = spectrum_components( ...
    analysis_m, field, grid, limbs);
first = zero_complex_cells(N, limbs);
second = zero_complex_cells(N, limbs);

for theta_index = 1:double(grid.ts)
    sine_theta = grid.sine_theta{theta_index};
    cosine_theta = grid.cosine_theta{theta_index};
    north = all(sine_theta == 0) && xapprox(cosine_theta) > 0;
    south = all(sine_theta == 0) && xapprox(cosine_theta) < 0;
    [p_values, d_values] = angular_basis( ...
        N, absolute_m, sine_theta, cosine_theta, limbs);
    for n = max(1, absolute_m):N
        p = p_values{n + 1};
        d = d_values{n + 1};
        if north || south
            if absolute_m == 1
                pole_factor = analysis_m;
                if south, pole_factor = -pole_factor; end
                v = smultiply_x(d, xfrom(pole_factor, limbs));
            else
                v = szero(limbs);
            end
        else
            v = smultiply_x(p, xdivide( ...
                xfrom(analysis_m, limbs), sine_theta));
        end

        radial_projection = cmultiply_sr(C_r{theta_index}, p);
        d_phi_projection = cmultiply_sr(C_phi{theta_index}, d);
        m_theta_projection = cmultiply_sr(C_theta{theta_index}, v);
        d_theta_projection = cmultiply_sr(C_theta{theta_index}, d);
        m_phi_projection = cmultiply_sr(C_phi{theta_index}, v);
        alpha = alpha_value(n, analysis_m, limbs);
        imaginary_unit = cfrom_complex(1i, limbs);
        first_projection = cadd(cmultiply( ...
            m_theta_projection, imaginary_unit), ...
            cnegate(d_phi_projection));
        first{n} = cadd(first{n}, cmultiply( ...
            cmultiply_x(radial{n}, alpha), first_projection));

        second_projection = cadd(d_theta_projection, ...
            cmultiply(m_phi_projection, imaginary_unit));
        increment = cmultiply( ...
            cmultiply_x(radial_two{n}, alpha), second_projection);
        if ~farfield
            beta = xdivide(xfrom(n*(n + 1), limbs), argument);
            increment = cadd(increment, cmultiply( ...
                cmultiply_x(radial{n}, xmultiply(alpha, beta)), ...
                radial_projection));
        end
        second{n} = cadd(second{n}, increment);
    end
end

integration = sdivide(ssqrt(phys.eta),phys.k);
if mod(abs(output_m), 2) ~= 0, integration = snegate(integration); end
for n = max(1, abs(output_m)):N
    denominator_one = cmultiply(radial{n}, radial{n});
    denominator_two = cmultiply(radial_two{n}, radial_two{n});
    if ~farfield
        correction = xdivide(xfrom(n*(n + 1), limbs), ...
            xmultiply(argument, argument));
        denominator_two = cadd(denominator_two, ...
            cmultiply_x(denominator_one, correction));
    end
    first{n} = cdivide(cmultiply_sr(first{n}, integration), ...
        denominator_one);
    second{n} = cdivide(cmultiply_sr(second{n}, integration), ...
        denominator_two);
end
factor = cfrom_complex(1,limbs);
if isfield(field,'precision_magnetic') && field.precision_magnetic
    factor = cmultiply_sr(cfrom_complex(1i,limbs),sdivide(sfrom_x(xfrom(1,limbs)),phys.eta));
end
if isfield(field,'precision_radius_normalization')
    kr = sunscale(smultiply(phys.k,phys.reference));
    [sn,cs] = xsincos(kr);
    factor = cmultiply(factor,cmultiply_x(cfrom_xy(cs,-sn), ...
        xmultiply(xsqrt(xscale(xconstant_pi(limbs),4)),kr)));
end
for n = 1:N
    first{n} = cmultiply(first{n},factor);
    second{n} = cmultiply(second{n},factor);
end
end

function value = field_value(buffer, row, column, limbs)
r = szero(limbs); i = szero(limbs);
for l=1:limbs
    r = sadd(r,snormalize(xfrom(real(buffer(row,column,l)),limbs),real(buffer(row,column,limbs+l))));
    i = sadd(i,snormalize(xfrom(imag(buffer(row,column,l)),limbs),imag(buffer(row,column,limbs+l))));
end
value = cfrom_sr(r,i);
end

function value = boundary_value(buffer,row,L)
value = szero(L);
for l=1:L
    value = sadd(value,snormalize(xfrom(buffer(row,l),L),buffer(row,L+l)));
end
end

function value = sunscale(input)
value = pow2(input.m,input.e);
if any(~isfinite(value)) || any(pow2(value,-input.e) ~= input.m)
    error('imported_swe:PhysicalInputRange','Dimensionless input exceeds selected arithmetic range.');
end
end

function value = ssqrt(input)
half = floor(input.e/2);
value = snormalize(xsqrt(pow2(input.m,input.e-2*half)),half);
end

function [phys,v] = physical_core(buffer,L)
v = cell(16,1);
for k=1:16, v{k} = boundary_value(buffer,k,L); end
for k=1:9
    if xapprox(v{k}.m)<=0,error('imported_swe:PhysicalInput','Physical values must be positive at selected precision.');end
end
two_pi = sfrom_x(xscale(xconstant_pi(L),2));
if buffer(14,1)==1, k = smultiply(v{5},sdivide(v{1},v{16}));
elseif buffer(14,1)==2, k = smultiply(sdivide(two_pi,v{8}),sdivide(v{1},v{16}));
else, k = smultiply(two_pi,sdivide(v{1},v{2})); end
if buffer(15,1)==1, eta = v{6};
elseif buffer(15,1)==2, eta = sdivide(sfrom_x(xfrom(1,L)),v{7});
else, eta = ssqrt(sdivide(v{3},v{4})); end
if xapprox(k.m)<=0 || xapprox(eta.m)<=0 || xapprox(v{9}.m)<=0
    error('imported_swe:PhysicalInput','Physical values must be positive at selected precision.');
end
phys = struct('k',k,'eta',eta,'radius',v{9},'reference',v{10});
v{5}=k;v{6}=eta;v{7}=sdivide(sfrom_x(xfrom(1,L)),eta);v{8}=sdivide(two_pi,k);
end

function [field,grid] = sampling_core(field,grid,limbs,boundary)
pi_value = xconstant_pi(limbs);
one = xfrom(1,limbs);
meta = grid.precision_sampling;
grid.sine_theta = cell(grid.ts,1); grid.cosine_theta = cell(grid.ts,1);
grid.precise_weights = cell(grid.ts,1); grid.phase_base = cell(grid.ps,1);
grid.sine_phi = cell(grid.ps,1); grid.cosine_phi = cell(grid.ps,1);
for t = 1:grid.ts
    angle = sunscale(boundary_value(boundary,16+t,limbs));
    if meta(1) == 3
        angle = xadd(sunscale(boundary_value(boundary,11,limbs)), ...
            xmultiply(angle,sunscale(boundary_value(boundary,12,limbs))));
    end
    if meta(1) == 1 || meta(1) == 3
        angle = xdivide(xmultiply(angle,pi_value),xfrom(180,limbs));
    end
    [st,ct] = xsincos(angle);
    if meta(1) == 2
        for iteration = 1:20
            [pn,derivative] = legendre_core(ct,grid.ts,limbs);
            next = xsubtract(ct,xdivide(pn,derivative));
            if isequal(next,ct), break; end
            ct = next;
        end
        st = xsqrt(xsubtract(one,xmultiply(ct,ct)));
    elseif all(angle == 0)
        st = xzero(limbs); ct = one;
    elseif all(xsubtract(angle,pi_value) == 0)
        st = xzero(limbs); ct = xscale(one,-1);
    end
    grid.sine_theta{t} = st; grid.cosine_theta{t} = ct;
    if meta(3) == 1
        [~,derivative] = legendre_core(ct,grid.ts,limbs);
        weight = xdivide(xfrom(2,limbs),xmultiply( ...
            xsubtract(one,xmultiply(ct,ct)),xmultiply(derivative,derivative)));
    else
        K = grid.ts-1;
        if t == 1 || t == grid.ts
            weight = xdivide(one,xfrom(K*K-double(mod(K,2)==0),limbs));
        else
            a = xdivide(xscale(pi_value,t-1),xfrom(K,limbs));
            v = one;
            for j = 1:floor((K-1)/2)
                [~,cs] = xsincos(xscale(a,2*j));
                v = xsubtract(v,xdivide(xscale(cs,2),xfrom(4*j*j-1,limbs)));
            end
            if mod(K,2) == 0
                [~,cs] = xsincos(xscale(a,K));
                v = xsubtract(v,xdivide(cs,xfrom(K*K-1,limbs)));
            end
            weight = xdivide(xscale(v,2),xfrom(K,limbs));
        end
    end
    grid.precise_weights{t} = weight;
end
for p = 1:grid.ps
    a = sunscale(boundary_value(boundary,16+grid.ts+p,limbs));
    if meta(2) == 1, a = xdivide(xmultiply(a,pi_value),xfrom(180,limbs));
    elseif meta(2) == 2, a = xdivide(xscale(pi_value,2*(p-1)),xfrom(grid.ps,limbs)); end
    [sp,cp] = xsincos(a);
    grid.sine_phi{p} = sp; grid.cosine_phi{p} = cp;
    grid.phase_base{p} = cfrom_xy(cp,sp);
end
field.values = cell(3,grid.ps,grid.ts);
names = {'E_r','E_theta','E_phi'};
for t = 1:grid.ts
    for p = 1:grid.ps
        for c = 1:3
            field.values{c,p,t} = field_value(field.(names{c}),p,t,limbs);
        end
        if meta(6) ~= 0
            basis = field.E_r(p,t,2*limbs+2);
            code = real(basis);
            et = field.values{2,p,t}; ep = field.values{3,p,t};
            if abs(code) == 2
                inv = xdivide(one,xsqrt(xfrom(2,limbs)));
                ex = cmultiply_x(cadd(et,ep),inv);
                ey = cmultiply(cmultiply_x(cadd(et,cmultiply_x(ep,xfrom(-1,limbs))),inv), ...
                    cfrom_xy(xzero(limbs),xfrom(-sign(code),limbs)));
            else
                ex = et; ey = ep;
            end
            if abs(code) ~= 1
                a = xdivide(xscale(pi_value,imag(basis)),xfrom(180,limbs));
                [sn,cs] = xsincos(a);
                field.values{2,p,t} = cadd(cmultiply_x(ex,cs),cmultiply_x(ey,sn));
                field.values{3,p,t} = cadd(cmultiply_x(ex,xscale(sn,-1)),cmultiply_x(ey,cs));
            end
        end
    end
end
if meta(4) == 0, return; end
phi0 = xdivide(xmultiply(pi_value,sunscale(boundary_value(boundary,13,limbs))),xfrom(180,limbs));
[s0,c0] = xsincos(phi0);
for t = 1:grid.ts
    et0 = field.values{2,1,t}; ep0 = field.values{3,1,t};
    for p = 1:grid.ps
        cp = grid.cosine_phi{p}; sp = grid.sine_phi{p};
        cd = xadd(xmultiply(cp,c0),xmultiply(sp,s0));
        sd = xsubtract(xmultiply(sp,c0),xmultiply(cp,s0));
        if meta(4) == 1
            et = cadd(cmultiply_x(et0,cd),cmultiply_x(ep0,sd));
            ep = cadd(cmultiply_x(et0,xscale(sd,-1)),cmultiply_x(ep0,cd));
        elseif meta(4) == 2 || meta(4) == 3
            if meta(4) == 2, sd = xscale(sd,-1); end
            phase = cfrom_xy(cd,sd);
            et = cmultiply(et0,phase); ep = cmultiply(ep0,phase);
        else
            et = et0; ep = ep0;
        end
        field.values{2,p,t} = et; field.values{3,p,t} = ep;
    end
    if all(grid.sine_theta{t} == 0)
        vx = czero(limbs); vy = czero(limbs); ct = grid.cosine_theta{t};
        for p = 1:grid.ps
            cp = grid.cosine_phi{p}; sp = grid.sine_phi{p};
            et = field.values{2,p,t}; ep = field.values{3,p,t};
            vx = cadd(vx,cadd(cmultiply_x(et,xmultiply(ct,cp)),cmultiply_x(ep,xscale(sp,-1))));
            vy = cadd(vy,cadd(cmultiply_x(et,xmultiply(ct,sp)),cmultiply_x(ep,cp)));
        end
        inv = xdivide(one,xfrom(grid.ps,limbs));
        vx = cmultiply_x(vx,inv); vy = cmultiply_x(vy,inv);
        for p = 1:grid.ps
            cp = grid.cosine_phi{p}; sp = grid.sine_phi{p};
            field.values{2,p,t} = cadd(cmultiply_x(vx,xmultiply(ct,cp)),cmultiply_x(vy,xmultiply(ct,sp)));
            field.values{3,p,t} = cadd(cmultiply_x(vx,xscale(sp,-1)),cmultiply_x(vy,cp));
        end
    end
end
end

function [pn,derivative] = legendre_core(z,N,limbs)
previous = xfrom(1,limbs); pn = z;
for n = 2:N
    next = xdivide(xsubtract(xscale(xmultiply(z,pn),2*n-1), ...
        xscale(previous,n-1)),xfrom(n,limbs));
    previous = pn; pn = next;
end
derivative = xdivide(xscale(xsubtract(xmultiply(z,pn),previous),N), ...
    xsubtract(xmultiply(z,z),xfrom(1,limbs)));
end

function [C_r, C_theta, C_phi] = spectrum_components(m, field, grid, limbs)
theta_count = double(grid.ts);
phi_count = double(grid.ps);
C_r = zero_complex_cells(theta_count, limbs);
C_theta = zero_complex_cells(theta_count, limbs);
C_phi = zero_complex_cells(theta_count, limbs);
dphi = xdivide(xscale(xconstant_pi(limbs), 2), ...
    xfrom(phi_count, limbs));
phase = cell(phi_count, 1);
for phi_index = 1:phi_count
    phase{phi_index} = complex_integer_power(grid.phase_base{phi_index},m,limbs);
end
for theta_index = 1:theta_count
    radial_sum = czero(limbs);
    theta_sum = czero(limbs);
    phi_sum = czero(limbs);
    for phi_index = 1:phi_count
        radial_sum = cadd(radial_sum, cmultiply(phase{phi_index}, ...
            field.values{1,phi_index,theta_index}));
        theta_sum = cadd(theta_sum, cmultiply(phase{phi_index}, ...
            field.values{2,phi_index,theta_index}));
        phi_sum = cadd(phi_sum, cmultiply(phase{phi_index}, ...
            field.values{3,phi_index,theta_index}));
    end
    weight = xmultiply(dphi, ...
        grid.precise_weights{theta_index});
    C_r{theta_index} = cmultiply_x(radial_sum, weight);
    C_theta{theta_index} = cmultiply_x(theta_sum, weight);
    C_phi{theta_index} = cmultiply_x(phi_sum, weight);
end
end

function [radial, radial_two, argument] = radial_functions( ...
        N, radius_m, phys, limbs, bits, farfield)
if farfield
    argument = xfrom(1, limbs);
    [radial, radial_two] = farfield_radial(N, limbs);
else
    argument = sunscale(smultiply(phys.k,phys.radius));
    [radial, radial_two] = outgoing_radial(N, argument, limbs, bits);
end
end

function [radial, radial_two] = outgoing_radial(N, argument, limbs, bits)
j = regular_radial(N, argument, limbs, bits);
highest = N + 1;
y = cell(1, highest + 1);
[sine_value, cosine_value] = xsincos(argument);
argument_squared = xmultiply(argument, argument);
y{1} = sfrom_x(xscale(xdivide(cosine_value, argument), -1));
y{2} = sfrom_x(xsubtract( ...
    xscale(xdivide(cosine_value, argument_squared), -1), ...
    xdivide(sine_value, argument)));
for n = 1:(highest - 1)
    factor = xdivide(xfrom(2*n + 1, limbs), argument);
    y{n + 2} = ssubtract(smultiply_x(y{n + 1}, factor), y{n});
end
radial = cell(1, N);
radial_two = cell(1, N);
for n = 1:N
    radial{n} = cfrom_sr(j{n + 1}, y{n + 1});
    j_two = sdivide_x(ssubtract( ...
        smultiply_x(j{n}, xfrom(n + 1, limbs)), ...
        smultiply_x(j{n + 2}, xfrom(n, limbs))), ...
        xfrom(2*n + 1, limbs));
    y_two = sdivide_x(ssubtract( ...
        smultiply_x(y{n}, xfrom(n + 1, limbs)), ...
        smultiply_x(y{n + 2}, xfrom(n, limbs))), ...
        xfrom(2*n + 1, limbs));
    radial_two{n} = cfrom_sr(j_two, y_two);
end
end

function j = regular_radial(N, argument, limbs, bits)
highest = N + 1;
j = cell(1, highest + 1);
[sine_value, cosine_value] = xsincos(argument);
argument_squared = xmultiply(argument, argument);
j{1} = sfrom_x(xdivide(sine_value, argument));
j{2} = sfrom_x(xsubtract(xdivide(sine_value, argument_squared), ...
    xdivide(cosine_value, argument)));
if xapprox(argument) > N + 20
    for n = 1:(highest - 1)
        factor = xdivide(xfrom(2*n + 1, limbs), argument);
        j{n + 2} = ssubtract(smultiply_x(j{n + 1}, factor), j{n});
    end
else
    limit = highest + max(96, bits + 16);
    work = cell(1, limit + 2);
    for index = 1:(limit + 2), work{index} = szero(limbs); end
    work{limit + 1} = sfrom_x(xfrom(1, limbs));
    for n = limit:-1:1
        factor = xdivide(xfrom(2*n + 1, limbs), argument);
        work{n} = ssubtract(smultiply_x(work{n + 1}, factor), ...
            work{n + 2});
    end
    normalization = sdivide(j{1}, work{1});
    for n = 0:highest
        j{n + 1} = smultiply(work{n + 1}, normalization);
    end
end
end

function [radial, radial_two] = farfield_radial(N, limbs)
radial = cell(1, N);
radial_two = cell(1, N);
scale = xsqrt(xscale(xconstant_pi(limbs), 4));
minus_i = cfrom_xy(xzero(limbs), xfrom(-1, limbs));
for n = 1:N
    radial{n} = cmultiply_x( ...
        complex_integer_power(minus_i, n + 1, limbs), scale);
    radial_two{n} = cmultiply_x( ...
        complex_integer_power(minus_i, n, limbs), scale);
end
end

function [p_values, d_values] = angular_basis( ...
        N, absolute_m, sine_theta, cosine_theta, limbs)
p_values = cell(1, N + 1);
d_values = cell(1, N + 1);
for index = 1:(N + 1)
    p_values{index} = szero(limbs);
    d_values{index} = szero(limbs);
end
previous_p = sfrom_x(xdivide(xfrom(1, limbs), xsqrt(xfrom(2, limbs))));
previous_d = szero(limbs);
for order = 1:absolute_m
    factor = xsqrt(xdivide(xfrom(2*order + 1, limbs), ...
        xfrom(2*order, limbs)));
    next_p = smultiply_x(previous_p, xmultiply(factor, sine_theta));
    next_d = smultiply_x(sadd(smultiply_x(previous_p, cosine_theta), ...
        smultiply_x(previous_d, sine_theta)), factor);
    previous_p = next_p;
    previous_d = next_d;
end
p_values{absolute_m + 1} = previous_p;
d_values{absolute_m + 1} = previous_d;
if absolute_m >= N, return; end
factor = xsqrt(xfrom(2*absolute_m + 3, limbs));
current_p = smultiply_x(previous_p, xmultiply(factor, cosine_theta));
current_d = smultiply_x(sadd( ...
    smultiply_x(previous_p, xscale(sine_theta, -1)), ...
    smultiply_x(previous_d, cosine_theta)), factor);
p_values{absolute_m + 2} = current_p;
d_values{absolute_m + 2} = current_d;
for n = (absolute_m + 2):N
    nn = xfrom(n, limbs);
    mm = xfrom(absolute_m, limbs);
    nn_squared = xmultiply(nn, nn);
    mm_squared = xmultiply(mm, mm);
    a = xsqrt(xdivide(xsubtract(xscale(nn_squared, 4), ...
        xfrom(1, limbs)), xsubtract(nn_squared, mm_squared)));
    nm1 = xfrom(n - 1, limbs);
    b = xsqrt(xdivide(xmultiply(xfrom(2*n + 1, limbs), ...
        xsubtract(xmultiply(nm1, nm1), mm_squared)), ...
        xmultiply(xfrom(2*n - 3, limbs), ...
        xsubtract(nn_squared, mm_squared))));
    next_p = ssubtract(smultiply_x(current_p, ...
        xmultiply(a, cosine_theta)), smultiply_x(previous_p, b));
    next_d = ssubtract(smultiply_x(sadd( ...
        smultiply_x(current_p, xscale(sine_theta, -1)), ...
        smultiply_x(current_d, cosine_theta)), a), ...
        smultiply_x(previous_d, b));
    previous_p = current_p;
    previous_d = current_d;
    current_p = next_p;
    current_d = next_d;
    p_values{n + 1} = current_p;
    d_values{n + 1} = current_d;
end
end

function value = alpha_value(n, m, limbs)
denominator = xsqrt(xmultiply(xscale(xconstant_pi(limbs), 2), ...
    xfrom(n*(n + 1), limbs)));
value = xdivide(xfrom(1, limbs), denominator);
if m > 0 && mod(m, 2) ~= 0, value = xscale(value, -1); end
end

function payload = precision_payload( ...
        first, second, m_values, N, limbs, precision, bits)
payload = struct( ...
    'format_id', 'drd_hansen_q_binary_limb_v1', ...
    'precision', precision, 'precision_bits', bits, ...
    'component_count', limbs, 'storage', 'active_m', ...
    'order_N', N, 'm_values', m_values, ...
    'Q1', pack_values(first, limbs, precision, bits), ...
    'Q2', pack_values(second, limbs, precision, bits), ...
    'coefficient_convention', ...
        'power_normalized_hansen_Q_smn_c3_hankel1');
end

function payload = pack_values(values, limbs, precision, bits)
[rows, columns] = size(values);
real_limb = zeros(rows, columns, limbs);
imag_limb = zeros(rows, columns, limbs);
real_exponent2 = zeros(rows, columns, limbs, 'int64');
imag_exponent2 = zeros(rows, columns, limbs, 'int64');
for row = 1:rows
    for column = 1:columns
        value = values{row, column};
        real_limb(row, column, :) = reshape(value.r.m, 1, 1, limbs);
        imag_limb(row, column, :) = reshape(value.i.m, 1, 1, limbs);
        real_exponent2(row, column, :) = int64(value.r.e);
        imag_exponent2(row, column, :) = int64(value.i.e);
    end
end
payload = struct('format_id', 'drd_binary_limb_complex_v1', ...
    'precision', precision, 'precision_bits', bits, ...
    'component_count', limbs, 'real_limb', real_limb, ...
    'real_exponent2', real_exponent2, 'imag_limb', imag_limb, ...
    'imag_exponent2', imag_exponent2);
end

function values = zero_complex_cells(count, limbs)
values = cell(1, count);
for index = 1:count, values{index} = czero(limbs); end
end

function value = complex_integer_power(base, exponent, limbs)
if exponent < 0
    base.i = snegate(base.i);
    exponent = -exponent;
end
value = cfrom_xy(xfrom(1, limbs), xzero(limbs));
while exponent > 0
    if mod(exponent, 2) ~= 0, value = cmultiply(value, base); end
    base = cmultiply(base, base);
    exponent = floor(exponent/2);
end
end

function value = czero(limbs)
value = cfrom_sr(szero(limbs), szero(limbs));
end

function value = cfrom_complex(input, limbs)
value = cfrom_xy(xfrom(real(input), limbs), xfrom(imag(input), limbs));
end

function value = cfrom_xy(real_value, imag_value)
value = cfrom_sr(sfrom_x(real_value), sfrom_x(imag_value));
end

function value = cfrom_sr(real_value, imag_value)
value = struct('r', real_value, 'i', imag_value);
end

function value = cadd(first, second)
value = cfrom_sr(sadd(first.r, second.r), sadd(first.i, second.i));
end

function value = cnegate(input)
value = cfrom_sr(snegate(input.r), snegate(input.i));
end

function value = cconjugate(input)
value = cfrom_sr(input.r, snegate(input.i));
end

function value = cmultiply(first, second)
value = cfrom_sr(ssubtract(smultiply(first.r, second.r), ...
    smultiply(first.i, second.i)), sadd(smultiply(first.r, second.i), ...
    smultiply(first.i, second.r)));
end

function value = cmultiply_sr(input, factor)
value = cfrom_sr(smultiply(input.r, factor), smultiply(input.i, factor));
end

function value = cmultiply_x(input, factor)
value = cfrom_sr(smultiply_x(input.r, factor), ...
    smultiply_x(input.i, factor));
end

function value = cdivide(numerator, denominator)
denominator_squared = sadd(smultiply(denominator.r, denominator.r), ...
    smultiply(denominator.i, denominator.i));
product = cmultiply(numerator, cconjugate(denominator));
value = cfrom_sr(sdivide(product.r, denominator_squared), ...
    sdivide(product.i, denominator_squared));
end

function value = capprox(input)
value = sapprox(input.r) + 1i*sapprox(input.i);
end

function value = szero(limbs)
value = struct('m', xzero(limbs), 'e', 0);
end

function value = sfrom_x(input)
value = snormalize(input, 0);
end

function value = snormalize(mantissa, exponent)
value = struct('m', mantissa, 'e', exponent);
active = find(mantissa ~= 0, 1, 'first');
if isempty(active)
    value.m(:) = 0;
    value.e = 0;
    return;
end
[~, shift] = log2(abs(mantissa(active)));
value.m = pow2(value.m, -shift);
value.e = value.e + shift;
end

function value = sadd(first, second)
if all(first.m == 0), value = second; return; end
if all(second.m == 0), value = first; return; end
if first.e < second.e
    temporary = first; first = second; second = temporary;
end
difference = first.e - second.e;
if difference > 53*numel(first.m) + 4
    value = first;
    return;
end
value = snormalize(real_accumulate([first.m, ...
    pow2(second.m, -difference)], numel(first.m)), first.e);
end

function value = snegate(input)
value = input;
value.m = -value.m;
end

function value = ssubtract(first, second)
value = sadd(first, snegate(second));
end

function value = smultiply(first, second)
if all(first.m == 0) || all(second.m == 0)
    value = szero(numel(first.m));
else
    value = snormalize(real_multiply( ...
        first.m, second.m, numel(first.m)), first.e + second.e);
end
end

function value = smultiply_x(input, factor)
if all(input.m == 0) || all(factor == 0)
    value = szero(numel(input.m));
else
    value = snormalize(real_multiply( ...
        input.m, factor, numel(input.m)), input.e);
end
end

function value = sdivide(first, second)
if all(second.m == 0)
    error('imported_swe:ExpansionDivide', 'Scaled denominator is zero.');
end
value = snormalize(real_divide( ...
    first.m, second.m, numel(first.m)), first.e - second.e);
end

function value = sdivide_x(input, divisor)
if all(divisor == 0)
    error('imported_swe:ExpansionDivide', 'Expansion denominator is zero.');
end
value = snormalize(real_divide( ...
    input.m, divisor, numel(input.m)), input.e);
end

function value = sapprox(input)
value = pow2(sum(input.m), input.e);
end

function value = xfrom(input, limbs)
value = zeros(1, limbs);
value(1:numel(input)) = double(input);
end

function value = xzero(limbs)
value = zeros(1, limbs);
end

function value = xconstant_pi(limbs)
components = [3.141592653589793116e+00, ...
    1.224646799147353207e-16, -2.994769809718339666e-33, ...
    1.112454220863365282e-49];
value = components(1:limbs);
end

function value = xadd(first, second)
value = real_accumulate([first, second], numel(first));
end

function value = xsubtract(first, second)
value = xadd(first, -second);
end

function value = xscale(input, factor)
value = real_multiply(input, xfrom(factor, numel(input)), numel(input));
end

function value = xmultiply(first, second)
value = real_multiply(first, second, numel(first));
end

function value = xdivide(numerator, denominator)
if all(denominator == 0)
    error('imported_swe:ExpansionDivide', 'Expansion denominator is zero.');
end
value = real_divide(numerator, denominator, numel(numerator));
end

function value = xsqrt(input)
if xapprox(input) < 0
    error('imported_swe:ExpansionSqrt', ...
        'Negative real square-root input.');
end
value = real_sqrt(input, numel(input));
end

function [sine_value, cosine_value] = xsincos(angle)
limbs = numel(angle);
half_pi = xscale(xconstant_pi(limbs), 0.5);
quadrant = round(xapprox(angle)/(pi/2));
remainder = xsubtract(angle, xscale(half_pi, quadrant));
square = xmultiply(remainder, remainder);
sine_term = remainder;
cosine_term = xfrom(1, limbs);
sine_value = sine_term;
cosine_value = cosine_term;
for order = 1:(18 + 12*limbs)
    sine_term = -xdivide(xmultiply(sine_term, square), ...
        xfrom((2*order)*(2*order + 1), limbs));
    cosine_term = -xdivide(xmultiply(cosine_term, square), ...
        xfrom((2*order - 1)*(2*order), limbs));
    sine_value = xadd(sine_value, sine_term);
    cosine_value = xadd(cosine_value, cosine_term);
end
switch mod(quadrant, 4)
    case 0
        return;
    case 1
        temporary = sine_value;
        sine_value = cosine_value;
        cosine_value = -temporary;
    case 2
        sine_value = -sine_value;
        cosine_value = -cosine_value;
    otherwise
        temporary = sine_value;
        sine_value = -cosine_value;
        cosine_value = temporary;
end
end

function value = xapprox(input)
value = sum(input);
end

function output = real_multiply(first, second, limbs)
terms = zeros(1, 2*limbs*limbs);
term = 0;
for first_index = 1:limbs
    for second_index = 1:limbs
        [product, residual] = two_product( ...
            first(first_index), second(second_index));
        term = term + 1; terms(term) = product;
        term = term + 1; terms(term) = residual;
    end
end
output = real_accumulate(terms, limbs);
end

function output = real_accumulate(terms, limbs)
output = zeros(1, limbs);
for term = terms
    residual = term;
    for index = 1:limbs
        [output(index), residual] = two_sum(output(index), residual);
    end
end
for pass = 1:2
    for index = 1:(limbs - 1)
        [output(index), output(index + 1)] = ...
            two_sum(output(index), output(index + 1));
    end
end
end

function output = real_divide(numerator, denominator, limbs)
output = zeros(1, limbs);
residual = numerator;
for iteration = 1:limbs
    term = residual(1)/denominator(1);
    output = real_accumulate([output, term], limbs);
    residual = real_accumulate([residual, -real_multiply( ...
        denominator, [term, zeros(1, limbs - 1)], limbs)], limbs);
end
end

function output = real_sqrt(input, limbs)
if all(input == 0)
    output = zeros(1, limbs);
    return;
end
output = [sqrt(sum(input)), zeros(1, limbs - 1)];
for iteration = 1:(limbs + 2)
    output = real_multiply(real_accumulate( ...
        [output, real_divide(input, output, limbs)], limbs), ...
        [0.5, zeros(1, limbs - 1)], limbs);
end
end

function [product, error_value] = two_product(first, second)
product = first*second;
splitter = 134217729;
first_split = splitter*first;
first_high = first_split - (first_split - first);
first_low = first - first_high;
second_split = splitter*second;
second_high = second_split - (second_split - second);
second_low = second - second_high;
error_value = ((first_high*second_high - product) + ...
    first_high*second_low + first_low*second_high) + first_low*second_low;
end

function [sum_value, error_value] = two_sum(first, second)
sum_value = first + second;
second_virtual = sum_value - first;
first_virtual = sum_value - second_virtual;
error_value = (first - first_virtual) + (second - second_virtual);
end
