function [ec,hc]=ptd_precision_mcode_core(data,meta)
%PTD_PRECISION_MCODE_CORE Shore-Yaghjian physical preparation and evaluation.
% Reuses the PTD expansion evaluator; raw geometry and fields enter arithmetic
% before normalization, projection, coefficient construction, or phase work.
l=meta.limbs;n=meta.ns;nt=meta.nt;f=meta.flags;il=meta.input_limbs;
raw=cell(size(data,1),1);
for j=1:numel(raw)
    v=xzero(l);
    for k=il:-1:1
        term=xfrom(complex(data(j,k),0),l);term.er=term.er+data(j,2*il+k);
        imagterm=xfrom(complex(0,data(j,il+k)),l);imagterm.ei=imagterm.ei+data(j,3*il+k);
        v=xadd(v,xadd(term,imagterm));
    end
    raw{j}=v;
end
src=reshape(raw(1:22*n),n,22);
targets=reshape(raw(22*n+(1:3*nt)),nt,3);
p=raw(22*n+3*nt+(1:7));
if ~xless(xzero(l),p{2})||~xless(xzero(l),p{3})|| ...
        ~xless(xzero(l),p{4})||~xless(xzero(l),p{5})
    error('ptd_shore_yaghjian:PhysicalScalar','Impedance, radius and regularization must be positive.');
end
prepared=struct('source_count',n,'point',{src(:,1:3)});
for row=1:n
    x=xnorm(src(row,4:6),l);y=xnorm(src(row,7:9),l);z=xnorm(src(row,10:12),l);
    d=xnorm(src(row,13:15),l);
    for c=1:3
        x{c}=xscale(x{c},f(6));y{c}=xscale(y{c},f(7));z{c}=xscale(z{c},f(6)*f(7));
        if f(8),d{c}=xscale(d{c},-1);end
    end
    ct=xclamp(xdot(d,z,l));
    st=xsqrt(xsubtract(xfrom(1,l),xmultiply(ct,ct)));
    if xless(st,p{5}),st=p{5};end
    lx=xdot(d,x,l);ly=xdot(d,y,l);
    rho=xsqrt(xadd(xmultiply(lx,lx),xmultiply(ly,ly)));
    if all(rho.r==0)
        sh=xzero(l);ch=xfrom(1,l);
    elseif rsign(lx.r)>=0
        ch=xsqrt(xdivide(xadd(rho,lx),xscale(rho,2)));
        sh=xdivide(xabs(ly),xscale(xmultiply(rho,ch),2));
    else
        sh=xsqrt(xdivide(xsubtract(rho,lx),xscale(rho,2)));
        ch=xdivide(xabs(ly),xscale(xmultiply(rho,sh),2));
    end
    side=1;if rsign(ly.r)<0,side=-1;end
    ez=xconjugate(xdot(src(row,16:18),z,l));
    hz=xconjugate(xdot(src(row,19:21),z,l));
    if f(9),ez=xscale(xconjugate(ez),-1);hz=xscale(xconjugate(hz),-1);end
    weight=xscale(xmultiply(xmultiply(p{6},p{7}),src{row,22}),f(6)*f(7));
    prepared.x_hat(row,:)=x;prepared.y_hat(row,:)=y;prepared.z_hat(row,:)=z;
    for c=1:3
        prepared.spectral_axis{row,c}=xsubtract(xmultiply(st,x{c}),xmultiply(ct,z{c}));
    end
    prepared.cos_theta_0{row,1}=ct;prepared.sin_theta_0{row,1}=st;
    prepared.cos_phi_0_half_abs{row,1}=ch;
    prepared.cot_theta_0{row,1}=xdivide(ct,st);
    prepared.tm_strength{row,1}=xscale(xmultiply(xmultiply(weight,ez), ...
        xdivide(xscale(sh,2),xmultiply(st,st))),f(10));
    prepared.te_strength{row,1}=xscale(xdivide(xmultiply(weight,hz),st),-side*f(11));
end
if f(1)
    for row=1:nt,targets(row,:)=xnorm(targets(row,:),l);end
end
phys=struct('k',p{1},'eta_0_imp',p{2});
settings=struct('eec_denominator_floor',p{4}, ...
    'shore_far_source_phase_sign',f(3),'shore_te_phi_sign',f(4),'shore_te_theta_sign',f(5), ...
    'shore_alpha_branch','principal');
if f(2),settings.shore_alpha_branch='project_convention';end
[~,~,detail]=ptd_evaluate_core(prepared,targets,phys,settings,meta.mode,p{3},true,true,l,'',true);
ec=wire(detail.E_precision_components);hc=wire(detail.H_precision_components);
end

function a=wire(p)
n=numel(p.real_exponent2);l=p.component_count;
a=[reshape(p.real_components,n,l),reshape(p.imag_components,n,l), ...
    repmat(p.real_exponent2(:),1,l),repmat(p.imag_exponent2(:),1,l)];
end

function v=xnorm(v,l)
m=xsqrt(xdot(v,v,l));
if all(m.r==0),error('ptd_shore_yaghjian:Direction','Zero direction vector.');end
for j=1:3,v{j}=xdivide(v{j},m);end
end

function a=xabs(a)
if rsign(a.r)<0,a=xscale(a,-1);end
end

function b=xless(a,c)
d=xsubtract(a,c);b=rsign(d.r)<0;
end

function s=rsign(r)
j=find(r~=0,1);s=0;if ~isempty(j),s=sign(r(j));end
end

function [r,e]=rnormalize(r,e)
j=find(r~=0,1);
if isempty(j),e=0;return;end
[~,shift]=log2(abs(r(j)));
r=pow2(r,-shift);e=e+shift;
end

function [r,e]=radd(a,ea,b,eb,l)
if all(a==0),r=b;e=eb;return;end
if all(b==0),r=a;e=ea;return;end
e=max(ea,eb);
r=real_accumulate([pow2(a,max(-1075,ea-e)),pow2(b,max(-1075,eb-e))],l);
[r,e]=rnormalize(r,e);
end

function [E, H, detail] = ptd_evaluate_core( ...
        prepared, targets, phys, settings, mode, radius, ...
        calculate_E, calculate_H, limbs, precision, return_components)
%PTD_SHORE_YAGHJIAN_EXPANSION Serial DD/QD edge-field calculation.
% Every operation in the source-target evaluation and accumulation is
% performed with a two- or four-limb floating-point expansion.

target_count = size(targets, 1);
source_count = prepared.source_count;
E = conditional_zeros(target_count, calculate_E);
H = conditional_zeros(target_count, calculate_H);
if return_components
    E_values = cell(target_count, 3);
    H_values = cell(target_count, 3);
end

k = xfrom(phys.k, limbs);
eta = xfrom(phys.eta_0_imp, limbs);
inverse_eta = xdivide(xfrom(1, limbs), eta);
inverse_four_pi = xdivide(xfrom(1, limbs), ...
    xscale(xconstant_pi(limbs), 4));
radius_value = xfrom(radius, limbs);
floor_value = xfrom(settings.eec_denominator_floor, limbs);
far_radial_phase = xfrom(1,limbs);
if strcmp(mode,'far'),far_radial_phase=xcis(xscale(xmultiply(k,radius_value),-1));end

started = tic;
for target_index = 1:target_count
    target_vector = xreal_vector(targets(target_index, :), limbs);
    electric_sum = xvector(limbs);
    magnetic_sum = xvector(limbs);
    for source_index = 1:source_count
        point = xreal_vector(prepared.point(source_index, :), limbs);
        if strcmp(mode, 'near')
            direction = xvector(limbs);
            distance_squared = xzero(limbs);
            for component = 1:3
                direction{component} = xsubtract( ...
                    target_vector{component}, point{component});
                distance_squared = xadd(distance_squared, xmultiply( ...
                    direction{component}, direction{component}));
            end
            distance = xsqrt(distance_squared);
            if all(distance.r == 0)
                error('ptd_shore_yaghjian:CoincidentPoints', ...
                    'PTD source and target points must not coincide.');
            end
            for component = 1:3
                direction{component} = xdivide( ...
                    direction{component}, distance);
            end
            common = xmultiply(xcis(xscale(xmultiply(k, distance), -1)), ...
                xdivide(inverse_four_pi, distance));
        else
            direction = target_vector;
            source_phase = xdot(direction, point, limbs);
            source_phase = xscale(xmultiply(k, source_phase), ...
                settings.shore_far_source_phase_sign);
            common = xmultiply(far_radial_phase, xcis(source_phase));
            common = xmultiply(common, ...
                xdivide(inverse_four_pi, radius_value));
        end

        x_hat = xreal_vector(prepared.x_hat(source_index, :), limbs);
        y_hat = xreal_vector(prepared.y_hat(source_index, :), limbs);
        z_hat = xreal_vector(prepared.z_hat(source_index, :), limbs);
        local_x = xdot(direction, x_hat, limbs);
        local_y = xdot(direction, y_hat, limbs);
        cos_theta = xclamp(xdot(direction, z_hat, limbs));
        sin_theta = xsqrt(xadd(xmultiply(local_x, local_x), ...
            xmultiply(local_y, local_y)));
        if all(sin_theta.r == 0)
            cos_phi = xfrom(1, limbs);
            sin_phi = xzero(limbs);
        else
            cos_phi = xdivide(local_x, sin_theta);
            sin_phi = xdivide(local_y, sin_theta);
        end

        theta_vector = xvector(limbs);
        phi_vector = xvector(limbs);
        for component = 1:3
            theta_vector{component} = xsubtract(xadd( ...
                xmultiply(xmultiply(cos_theta, cos_phi), x_hat{component}), ...
                xmultiply(xmultiply(cos_theta, sin_phi), y_hat{component})), ...
                xmultiply(sin_theta, z_hat{component}));
            phi_vector{component} = xadd( ...
                xscale(xmultiply(sin_phi, x_hat{component}), -1), ...
                xmultiply(cos_phi, y_hat{component}));
        end

        spectral = xreal_vector( ...
            prepared.spectral_axis(source_index, :), limbs);
        cos_gamma = xclamp(xdot(direction, spectral, limbs));
        cos_theta_0 = xfrom(prepared.cos_theta_0(source_index), limbs);
        sin_theta_0 = xfrom(prepared.sin_theta_0(source_index), limbs);
        mu = xdivide(xsubtract(cos_gamma, ...
            xmultiply(cos_theta_0, cos_theta_0)), ...
            xmultiply(sin_theta_0, sin_theta_0));
        alpha_argument = xscale(xsubtract(xfrom(1, limbs), mu), 0.5);
        if rsign(alpha_argument.r) >= 0
            sin_alpha_half = xsqrt(alpha_argument);
        else
            sin_alpha_half = xscale(xsqrt(xscale(alpha_argument, -1)), 1i);
            if strcmp(settings.shore_alpha_branch, 'project_convention')
                sin_alpha_half = xconjugate(sin_alpha_half);
            end
        end
        sin_alpha_half = xregularize(sin_alpha_half, floor_value);

        cos_phi_0_half_abs = xfrom( ...
            prepared.cos_phi_0_half_abs(source_index), limbs);
        shared_denominator = xregularize(xadd( ...
            cos_phi_0_half_abs, sin_alpha_half), floor_value);
        tm_strength = xfrom(prepared.tm_strength(source_index), limbs);
        tm_scalar = xmultiply(common, xmultiply( ...
            xdivide(sin_theta, shared_denominator), tm_strength));

        theta_term = xadd(xmultiply(cos_phi, cos_theta), ...
            xmultiply(xadd(xfrom(1, limbs), xscale( ...
            xmultiply(cos_phi_0_half_abs, sin_alpha_half), 2)), ...
            xscale(sin_theta, prepared.cot_theta_0(source_index))));
        te_denominator = xregularize(xmultiply( ...
            sin_alpha_half, shared_denominator), floor_value);
        te_strength = xscale(xfrom( ...
            prepared.te_strength(source_index), limbs), phys.eta_0_imp);
        te_scalar = xmultiply(common, ...
            xmultiply(xdivide(xfrom(1, limbs), te_denominator), te_strength));

        increment = xvector(limbs);
        for component = 1:3
            te_vector = xsubtract(xscale( ...
                xmultiply(sin_phi, phi_vector{component}), ...
                settings.shore_te_phi_sign), ...
                xscale(xmultiply(theta_term, theta_vector{component}), ...
                settings.shore_te_theta_sign));
            increment{component} = xadd( ...
                xmultiply(tm_scalar, theta_vector{component}), ...
                xmultiply(te_scalar, te_vector));
            electric_sum{component} = xadd( ...
                electric_sum{component}, increment{component});
        end
        if calculate_H
            magnetic_increment = { ...
                xsubtract(xmultiply(direction{2}, increment{3}), ...
                    xmultiply(direction{3}, increment{2})), ...
                xsubtract(xmultiply(direction{3}, increment{1}), ...
                    xmultiply(direction{1}, increment{3})), ...
                xsubtract(xmultiply(direction{1}, increment{2}), ...
                    xmultiply(direction{2}, increment{1}))};
            for component = 1:3
                magnetic_sum{component} = xadd(magnetic_sum{component}, ...
                    xmultiply(magnetic_increment{component}, inverse_eta));
            end
        end
    end
    for component = 1:3
        if calculate_E
            E(target_index, component) = xapprox(electric_sum{component});
            if return_components
                E_values{target_index, component} = electric_sum{component};
            end
        end
        if calculate_H
            H(target_index, component) = xapprox(magnetic_sum{component});
            if return_components
                H_values{target_index, component} = magnetic_sum{component};
            end
        end
    end
end

detail = struct('backend', 'mcode_serial', ...
    'implementation', 'serial_floating_point_expansion', ...
    'precision', precision, 'precision_propagated', true, ...
    'source_point_count', source_count, ...
    'target_point_count', target_count, 'elapsed_seconds', toc(started));
if return_components
    if calculate_E
        detail.E_precision_components = pack(E_values, target_count, limbs);
    end
    if calculate_H
        detail.H_precision_components = pack(H_values, target_count, limbs);
    end
end
end

function output = conditional_zeros(count, enabled)
if enabled, output = complex(zeros(count, 3)); else, output = []; end
end

function vector = xvector(limbs)
vector = {xzero(limbs), xzero(limbs), xzero(limbs)};
end

function vector = xreal_vector(input, limbs)
vector = cell(1, 3);
for index = 1:3, vector{index} = xfrom(input(index), limbs); end
end

function value = xdot(first, second, limbs)
value = xzero(limbs);
for index = 1:3
    value = xadd(value, xmultiply(first{index}, second{index}));
end
end

function value = xfrom(input, limbs)
if iscell(input),input=input{1};end
if isstruct(input),value=input;return;end
value=struct('r',zeros(1,limbs),'i',zeros(1,limbs),'er',0,'ei',0,'limbs',limbs);
[value.r,value.er]=rnormalize([real(double(input)),zeros(1,limbs-1)],0);
[value.i,value.ei]=rnormalize([imag(double(input)),zeros(1,limbs-1)],0);
end

function value = xzero(limbs)
value = xfrom(0, limbs);
end

function value = xconstant_pi(limbs)
components=[3.141592653589793116e+00,1.224646799147353207e-16, ...
    -2.994769809718339666e-33,1.112454220863365282e-49];
value=xzero(limbs);
[value.r,value.er]=rnormalize(components(1:limbs),0);
end

function value = xadd(first, second)
value=first;
[value.r,value.er]=radd(first.r,first.er,second.r,second.er,first.limbs);
[value.i,value.ei]=radd(first.i,first.ei,second.i,second.ei,first.limbs);
end

function value = xsubtract(first, second)
value = xadd(first, xscale(second, -1));
end

function value = xscale(input, factor)
if isnumeric(factor) && isscalar(factor)
    if factor==1,value=input;return;end
    if factor==-1,value=input;value.r=-value.r;value.i=-value.i;return;end
    if factor==0,value=xzero(input.limbs);return;end
    if factor==2||factor==0.5
        value=input;shift=1;if factor==0.5,shift=-1;end
        value.er=value.er+shift;value.ei=value.ei+shift;return;
    end
    if factor==1i
        value=input;value.r=-input.i;value.er=input.ei;value.i=input.r;value.ei=input.er;return;
    end
end
value = xmultiply(input, xfrom(factor, input.limbs));
end

function value = xmultiply(first, second)
l=first.limbs;value=xzero(l);
if all(first.i==0)&&all(second.i==0)
    [value.r,value.er]=rnormalize(real_multiply(first.r,second.r,l),first.er+second.er);
    return;
end
[rr,er]=rnormalize(real_multiply(first.r,second.r,l),first.er+second.er);
[ii,ei]=rnormalize(real_multiply(first.i,second.i,l),first.ei+second.ei);
[ri,eri]=rnormalize(real_multiply(first.r,second.i,l),first.er+second.ei);
[ir,eir]=rnormalize(real_multiply(first.i,second.r,l),first.ei+second.er);
[value.r,value.er]=radd(rr,er,-ii,ei,l);
[value.i,value.ei]=radd(ri,eri,ir,eir,l);
end

function value = xdivide(numerator, denominator)
l=numerator.limbs;
if all(denominator.i==0)
    if all(denominator.r==0),error('ptd_shore_yaghjian:Divide','Zero denominator.');end
    value=xzero(l);
    [value.r,value.er]=rnormalize(real_divide(numerator.r,denominator.r,l),numerator.er-denominator.er);
    [value.i,value.ei]=rnormalize(real_divide(numerator.i,denominator.r,l),numerator.ei-denominator.er);
    return;
end
d=xmultiply(denominator,xconjugate(denominator));
if all(d.r==0),error('ptd_shore_yaghjian:Divide','Zero denominator.');end
n=xmultiply(numerator,xconjugate(denominator));value=xzero(l);
[value.r,value.er]=rnormalize(real_divide(n.r,d.r,l),n.er-d.er);
[value.i,value.ei]=rnormalize(real_divide(n.i,d.r,l),n.ei-d.er);
end

function value = xsqrt(input)
l=input.limbs;
if all(input.i==0)
    if rsign(input.r)<0,error('ptd_shore_yaghjian:Sqrt','Negative square root.');end
    value=xzero(l);e=input.er;
    if mod(e,2)~=0,r=2*input.r;e=e-1;else,r=input.r;end
    [value.r,value.er]=rnormalize(real_sqrt(r,l),e/2);
    return;
end
m=xsqrt(xmultiply(input,xconjugate(input)));
rp=xsqrt(xscale(xadd(m,xreal(input)),0.5));
ip=xsqrt(xscale(xsubtract(m,xreal(input)),0.5));
if rsign(input.i)<0,ip=xscale(ip,-1);end
value=xadd(rp,xscale(ip,1i));
end

function value = xreal(input)
value = input;
value.i(:) = 0;
end

function value = ximag(input)
value=xzero(input.limbs);value.r=input.i;value.er=input.ei;
end

function value = xconjugate(input)
value = input;
value.i = -value.i;
end

function value = xclamp(input)
value=input;
if xless(input,xfrom(-1,input.limbs)),value=xfrom(-1,input.limbs);
elseif xless(xfrom(1,input.limbs),input),value=xfrom(1,input.limbs);end
end

function value = xregularize(input, floor_value)
m=xsqrt(xmultiply(input,xconjugate(input)));
if ~xless(m,floor_value),value=input;
elseif all(m.r==0),value=floor_value;
else,value=xmultiply(input,xdivide(floor_value,m));end
end

function value = xcis(angle)
limbs = angle.limbs;
half_pi = xscale(xconstant_pi(limbs), 0.5);
a=real(xapprox(angle));
if ~isfinite(a)||abs(a)>=2^45
    error('ptd_shore_yaghjian:PhaseRange','M-code/CUDA phase magnitude exceeds the supported 2^45 range.');
end
quadrant = round(a ./ (pi ./ 2));
remainder = xsubtract(angle, xscale(half_pi, quadrant));
remainder_squared = xmultiply(remainder, remainder);
sine_term = remainder;
cosine_term = xfrom(1, limbs);
sine_value = sine_term;
cosine_value = cosine_term;
for order = 1:(18 + 12 .* limbs)
    sine_term = xdivide(xscale(xmultiply(sine_term, remainder_squared), -1), ...
        xfrom((2*order)*(2*order+1), limbs));
    cosine_term = xdivide(xscale(xmultiply(cosine_term, remainder_squared), -1), ...
        xfrom((2*order-1)*(2*order), limbs));
    sine_value = xadd(sine_value, sine_term);
    cosine_value = xadd(cosine_value, cosine_term);
end
switch mod(quadrant, 4)
    case 0, sine = sine_value; cosine = cosine_value;
    case 1, sine = cosine_value; cosine = xscale(sine_value, -1);
    case 2, sine = xscale(sine_value, -1); cosine = xscale(cosine_value, -1);
    otherwise, sine = xscale(cosine_value, -1); cosine = sine_value;
end
value = cosine;
value.i = sine.r;
value.ei = sine.er;
end

function value = xapprox(input)
value=complex(pow2(sum(input.r),input.er),pow2(sum(input.i),input.ei));
end

function payload = pack(values, count, limbs)
r=zeros(count,3,limbs);i=r;er=zeros(count,3);ei=er;
for row=1:count
    for col=1:3
        v=values{row,col};r(row,col,:)=v.r;i(row,col,:)=v.i;
        er(row,col)=v.er;ei(row,col)=v.ei;
    end
end
payload=struct('real_components',r,'imag_components',i,'real_exponent2',er, ...
    'imag_exponent2',ei,'component_count',limbs);
end

function output = real_multiply(first, second, limbs)
terms = zeros(1, 2 .* limbs .* limbs);
term = 0;
for first_index = 1:limbs
    for second_index = 1:limbs
        if first(first_index)==0||second(second_index)==0,continue;end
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
    if term==0,continue;end
    residual = term;
    for index = 1:limbs
        [output(index), residual] = two_sum(output(index), residual);
        if residual==0,break;end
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
    if all(residual==0),break;end
    term = residual(1) ./ denominator(1);
    output = real_accumulate([output, term], limbs);
    residual = real_accumulate([residual, -real_multiply(denominator, ...
        [term, zeros(1, limbs - 1)], limbs)], limbs);
end
end

function output = real_sqrt(input, limbs)
if all(input == 0)
    output = zeros(1, limbs);
    return;
end
output = [sqrt(sum(input)), zeros(1, limbs - 1)];
for iteration = 1:(limbs + 2)
    quotient = real_divide(input, output, limbs);
    output = real_accumulate([output, quotient], limbs);
    output = real_multiply(output, [0.5, zeros(1, limbs - 1)], limbs);
end
end

function [product, error_value] = two_product(first, second)
product = first .* second;
splitter = 134217729;
first_split = splitter .* first;
first_high = first_split - (first_split - first);
first_low = first - first_high;
second_split = splitter .* second;
second_high = second_split - (second_split - second);
second_low = second - second_high;
error_value = ((first_high .* second_high - product) + ...
    first_high .* second_low + first_low .* second_high) + ...
    first_low .* second_low;
end

function [sum_value, error_value] = two_sum(first, second)
sum_value = first + second;
second_virtual = sum_value - first;
first_virtual = sum_value - second_virtual;
error_value = (first - first_virtual) + (second - second_virtual);
end
