function [field,info] = gaussian_precision_mcode_core(source,target,phys,options,precision)
%GAUSSIAN_PRECISION_MCODE_CORE Independent scaled Gaussian physics and transforms.
started=tic; limbs=1;
if strcmp(precision,'double_double'), limbs=2; end
if strcmp(precision,'quad_double'), limbs=4; end
[p,count,default_power]=drd_bor_closed_gaussian.core.gaussian_parameter_payloads(source,target,phys,options);
xyz=unpack(p.xyz,limbs); position=unpack(p.position,limbs);
rotation=unpack(p.rotation,limbs); normals=unpack(p.normal,limbs);
k=read(p.k,1,limbs); eta=read(p.eta,1,limbs);
taper=read(p.taper,1,limbs); angle=read(p.angle,1,limbs);
pi_value=drd_bor_closed_gaussian.core.gaussian_scaled_arithmetic('pi',limbs);
N=@(x) number(x,limbs);
zero=N(0); one=N(1); two=N(2);
cost=rcos(rdiv(rmul(angle,pi_value),N(180)));
logten=rlog(N(10));
b=rdiv(rsub(rdiv(rmul(N(20),rlog(rdiv(radd(one,cost),two))),logten),taper), ...
    rdiv(rmul(rmul(N(20),k),rsub(one,cost)),logten));
a=rmul(rmul(two,k),b);
integral=power_integral(a,limbs);
power=read(p.power,1,limbs);
if default_power, power=rmul(N(4),pi_value); end
unnormalized=rmul(rdiv(pi_value,rmul(eta,rmul(k,k))),integral);
normalization=rsqrt(rdiv(power,unnormalized));
[pol,far,current,model]=drd_bor_closed_gaussian.core.gaussian_precision_options(source,target,options);
E=cell(count,3); H=E; J=E;
for point=1:count
    local={zero,zero,zero};
    for c=1:3
        for g=1:3
            local{c}=radd(local{c},rmul(rsub(xyz{point,g},position{g}),rotation{g,c}));
        end
    end
    [el,hl]=point_field(local,k,eta,b,normalization,pol,far,limbs);
    for g=1:3
        E{point,g}=C(zero,zero); H{point,g}=C(zero,zero); J{point,g}=C(zero,zero);
        for c=1:3
            E{point,g}=cadd(E{point,g},cscale(el{c},rotation{g,c}));
            H{point,g}=cadd(H{point,g},cscale(hl{c},rotation{g,c}));
        end
    end
    if current
        length=rsqrt(radd(radd(rmul(normals{point,1},normals{point,1}), ...
            rmul(normals{point,2},normals{point,2})),rmul(normals{point,3},normals{point,3})));
        assert(any(length.c),'gaussian_source:TargetNormal','Target normal must be nonzero.');
        nv=cell(1,3);
        for c=1:3, nv{c}=rdiv(normals{point,c},length); end
        for c=1:3
            aa=mod(c,3)+1; bb=mod(c+1,3)+1;
            J{point,c}=cscale(csub(cscale(H{point,bb},nv{aa}),cscale(H{point,aa},nv{bb})),two);
        end
    end
end
field=struct('xyz_m',drd_bor_closed_gaussian.core.gaussian_precision_payload('double',p.xyz), ...
    'E_Vpm',[],'H_Apm',[],'J_Apm',[],'representation','full_finite_distance_field', ...
    'illumination_model','none_all_points_evaluated','time_convention','exp(+j*omega*t)');
data={E,H,J}; names={'E','H','J'}; units={'Vpm','Apm','Apm'};
for f=1:3
    if f==3 && ~current, continue; end
    payload=pack(data{f},limbs);
    field.([names{f} '_precision_components'])=payload;
    flat=drd_bor_closed_gaussian.core.gaussian_precision_payload('read',payload);
    field.([names{f} '_' units{f}])=drd_bor_closed_gaussian.core.gaussian_precision_payload('double',flat);
    if limbs==1
        scaled=drd_bor_closed_gaussian.core.gaussian_precision_payload('scaled',flat);
        if ~isempty(scaled), field.([names{f} '_mantissa_exponent'])=scaled; end
    end
end
detail=struct('geometry_precision','selected_precision','backend','mcode_serial', ...
    'normalization_constant',rvalue(normalization),'unnormalized_power_w',rvalue(unnormalized));
field.evaluated_model=model;
if current, field.normal_xyz=drd_bor_closed_gaussian.core.gaussian_precision_payload('double',p.normal); end
info=struct('algorithm',model,'backend','mcode_serial','precision',precision,'backend_info',detail,'elapsed_seconds',toc(started));
info.normalization_constant=rvalue(normalization);
info.unnormalized_power_w=rvalue(unnormalized);
info.normalization_precision_components=pack({C(normalization,zero)},limbs);
info.unnormalized_power_precision_components=pack({C(unnormalized,zero)},limbs);
if strcmp(precision,'fp64_scaled')
    info.normalization_mantissa_exponent=drd_bor_closed_gaussian.core.gaussian_precision_payload('scaled', ...
        drd_bor_closed_gaussian.core.gaussian_precision_payload('read',info.normalization_precision_components));
    info.unnormalized_power_mantissa_exponent=drd_bor_closed_gaussian.core.gaussian_precision_payload('scaled', ...
        drd_bor_closed_gaussian.core.gaussian_precision_payload('read',info.unnormalized_power_precision_components));
end
info.precision_bits=53*limbs;
info.precision_scope='full_precision_propagation';
end

function [e,h]=point_field(local,k,eta,b,normalization,pol,far,n)
N=@(v) number(v,n); z=N(0); one=N(1); two=N(2);
rho=rsqrt(radd(rmul(local{1},local{1}),rmul(local{2},local{2})));
radius=rsqrt(radd(rmul(rho,rho),rmul(local{3},local{3})));
assert(any(radius.c),'gaussian_source:Radius','The evaluation point coincides with the feed origin.');
cp=one; sp=z;
if any(rho.c), cp=rdiv(local{1},rho); sp=rdiv(local{2},rho); end
ct=rdiv(local{3},radius); st=rdiv(rho,radius);
if far
    eth={rmul(ct,cp),rmul(ct,sp),rneg(st)}; eph={rneg(sp),cp,z};
    amplitude=rmul(rmul(rdiv(normalization,rmul(k,radius)),rexp(rmul(rmul(k,b),ct))),radd(one,ct));
    common=cscale(cexp(C(z,rneg(rmul(k,radius)))),amplitude);
    if pol==1, etheta=cscale(common,cp); ephi=cscale(common,rneg(sp));
    elseif pol==2, etheta=cscale(common,sp); ephi=cscale(common,cp);
    else
        az=C(cp,sp); if pol==3, az.i=rneg(sp); end
        etheta=cscale(cmul(common,az),rdiv(one,rsqrt(two)));
        imag=one; if pol==3, imag=rneg(one); end
        ephi=cmul(etheta,C(z,imag));
    end
    e=cell(1,3); h=e;
    for c=1:3
        e{c}=cadd(cscale(etheta,eth{c}),cscale(ephi,eph{c}));
        h{c}=cadd(cscale(ephi,rneg(rdiv(eth{c},eta))),cscale(etheta,rdiv(eph{c},eta)));
    end
    return;
end
rv={C(local{1},z),C(local{2},z),C(local{3},b)};
r=csqrt(cadd(cadd(cmul(rv{1},rv{1}),cmul(rv{2},rv{2})),cmul(rv{3},rv{3})));
kr=cscale(r,k); inverse=cdiv(C(one,z),kr); imag=C(z,one);
q1=cadd(cmul(imag,inverse),cmul(inverse,inverse));
q2=csub(C(one,z),cmul(imag,inverse));
[ex,hx]=csp(rv,r,q1,q2,[1,0,0],[0,1,0],eta,n);
if pol==1, e=ex; h=hx;
else
    [ey,hy]=csp(rv,r,q1,q2,[0,1,0],[-1,0,0],eta,n);
    if pol==2, e=ey; h=hy;
    else
        im=one; if pol==3, im=rneg(one); end
        e=cell(1,3); h=e;
        for c=1:3
            e{c}=cscale(cadd(ex{c},cmul(C(z,im),ey{c})),rdiv(one,rsqrt(two)));
            h{c}=cscale(cadd(hx{c},cmul(C(z,im),hy{c})),rdiv(one,rsqrt(two)));
        end
    end
end
scalar=cscale(cdiv(cexp(cmul(C(z,rneg(k)),r)),kr),normalization);
for c=1:3, e{c}=cmul(e{c},scalar); h{c}=cmul(h{c},scalar); end
end

function [e,h]=csp(rv,r,q1,q2,ue,um,eta,n)
N=@(v) number(v,n); zero=N(0); one=C(N(1),zero);
uec=cell(1,3); umc=uec; de=C(zero,zero); dm=de;
for c=1:3
    uec{c}=C(N(ue(c)),zero); umc{c}=C(N(um(c)),zero);
    de=cadd(de,cscale(rv{c},N(ue(c)))); dm=cadd(dm,cscale(rv{c},N(um(c))));
end
re=ccross(rv,uec); rm=ccross(rv,umc);
te=ccross(re,rv); tm=ccross(rm,rv); r2=cmul(r,r);
e=cell(1,3); h=e;
for c=1:3
    erad=cmul(cscale(rv{c},N(2)),cmul(q1,de));
    hrad=cmul(cscale(rv{c},N(2)),cmul(q1,dm));
    e{c}=csub(cdiv(cadd(erad,cmul(te{c},csub(one,q1))),r2),cmul(cdiv(rm{c},r),q2));
    h{c}=cscale(cadd(cmul(cdiv(re{c},r),q2),cdiv(cadd(hrad,cmul(tm{c},csub(one,q1))),r2)),rdiv(N(1),eta));
end
end

function v=power_integral(a,n)
N=@(x) number(x,n); one=N(1); two=N(2); four=N(4);
if abs(rvalue(a))<.5
    v=N(0); term=one;
    for order=0:24+20*n
        if mod(order,2)==0, moment=radd(rdiv(two,N(order+1)),rdiv(two,N(order+3)));
        else, moment=rdiv(four,N(order+2)); end
        v=radd(v,rmul(term,moment)); term=rdiv(rmul(term,a),N(order+1));
    end
else
    inverse=rdiv(one,a); inverse2=rmul(inverse,inverse); inverse3=rmul(inverse2,inverse);
    v=rsub(rmul(rexp(a),radd(rsub(rmul(four,inverse),rmul(four,inverse2)),rmul(two,inverse3))), ...
        rmul(rmul(two,rexp(rneg(a))),inverse3));
end
end
function v=unpack(p,n)
v=cell(p.value_size);
assert(~any(p.imag_components(:)),'gaussian_source:Parameter','Physical parameters must be real.');
for i=1:numel(v), v{i}=read(p,i,n); end
end
function v=read(p,i,n), v=drd_bor_closed_gaussian.core.gaussian_scaled_arithmetic('load',p,i,n,'real'); end
function p=pack(v,n)
shape=size(v); p=struct('real_components',zeros([shape,n]),'imag_components',zeros([shape,n]), ...
    'real_exponent2',zeros([shape,n]),'imag_exponent2',zeros([shape,n]),'component_count',n,'value_size',shape);
for i=1:numel(v)
    for part={'real','imag'}
        a=v{i}.r; if strcmp(part{1},'imag'), a=v{i}.i; end
        data=drd_bor_closed_gaussian.core.gaussian_scaled_arithmetic('store',a);
        for l=1:n
            p.([part{1} '_components'])(i+numel(v)*(l-1))=data{1}(l);
            p.([part{1} '_exponent2'])(i+numel(v)*(l-1))=data{2}(l);
        end
    end
end
end
function v=number(a,n), v=drd_bor_closed_gaussian.core.gaussian_scaled_arithmetic('number',a,n); end
function v=radd(a,b), v=drd_bor_closed_gaussian.core.gaussian_scaled_arithmetic('add',a,b); end
function v=rsub(a,b), v=drd_bor_closed_gaussian.core.gaussian_scaled_arithmetic('subtract',a,b); end
function v=rmul(a,b), v=drd_bor_closed_gaussian.core.gaussian_scaled_arithmetic('multiply',a,b); end
function v=rdiv(a,b), v=drd_bor_closed_gaussian.core.gaussian_scaled_arithmetic('divide',a,b); end
function v=rneg(a), v=drd_bor_closed_gaussian.core.gaussian_scaled_arithmetic('negate',a); end
function v=rsqrt(a), v=drd_bor_closed_gaussian.core.gaussian_scaled_arithmetic('sqrt',a); end
function v=rexp(a), v=drd_bor_closed_gaussian.core.gaussian_scaled_arithmetic('exp',a); end
function v=rlog(a), v=drd_bor_closed_gaussian.core.gaussian_scaled_arithmetic('log',a); end
function v=rcos(a), cs=drd_bor_closed_gaussian.core.gaussian_scaled_arithmetic('cis',a); v=cs{1}; end
function v=rvalue(a), v=drd_bor_closed_gaussian.core.gaussian_scaled_arithmetic('double',a); end
function z=C(r,i), z=struct('r',r,'i',i); end
function z=cadd(a,b), z=C(radd(a.r,b.r),radd(a.i,b.i)); end
function z=csub(a,b), z=C(rsub(a.r,b.r),rsub(a.i,b.i)); end
function z=cmul(a,b), z=C(rsub(rmul(a.r,b.r),rmul(a.i,b.i)),radd(rmul(a.r,b.i),rmul(a.i,b.r))); end
function z=cscale(a,b), z=C(rmul(a.r,b),rmul(a.i,b)); end
function z=cdiv(a,b)
d=radd(rmul(b.r,b.r),rmul(b.i,b.i));
z=C(rdiv(radd(rmul(a.r,b.r),rmul(a.i,b.i)),d),rdiv(rsub(rmul(a.i,b.r),rmul(a.r,b.i)),d));
end
function z=cexp(a)
v=rexp(a.r); cs=drd_bor_closed_gaussian.core.gaussian_scaled_arithmetic('cis',a.i); z=C(rmul(v,cs{1}),rmul(v,cs{2}));
end
function z=csqrt(a)
n=numel(a.r.c); magnitude=rsqrt(radd(rmul(a.r,a.r),rmul(a.i,a.i)));
negative=a.r.c(1)<0; ar=a.r; if negative, ar=rneg(ar); end
major=rsqrt(rdiv(radd(magnitude,ar),number(2,n)));
if ~any(major.c), z=C(major,major); return; end
minor=rdiv(a.i,rmul(number(2,n),major));
if ~negative, z=C(major,minor);
elseif a.i.c(1)<0, z=C(rneg(minor),rneg(major));
else, z=C(minor,major); end
end
function v=ccross(a,b)
v=cell(1,3);
for c=1:3
    aa=mod(c,3)+1; bb=mod(c+1,3)+1;
    v{c}=csub(cmul(a{aa},b{bb}),cmul(a{bb},b{aa}));
end
end
function v=option(s,n,d), v=d; if isfield(s,n) && ~isempty(s.(n)), v=s.(n); end, end
