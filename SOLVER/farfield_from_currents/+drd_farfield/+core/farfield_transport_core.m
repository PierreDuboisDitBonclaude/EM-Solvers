function [field,info] = farfield_transport_core(source,target,phys,options)
%FARFIELD_TRANSPORT_CORE Direct radiation with retained input/output precision.
started=tic;
algorithm=lower(strtrim(char(option(options,'algorithm','direct'))));
if ~strcmp(algorithm,'direct')
    error('farfield_from_currents:Algorithm','Only Direct supports scaled/DD/QD/MPFR. NUFFT requires fp64_compat.');
end
[backend,n,bits]=drd_farfield.core.direct_transport_backend(options,'farfield_from_currents');
xyz=drd_farfield.core.direct_precision_payload('quantity',source,'xyz_m',{'xyz'});
j=drd_farfield.core.direct_precision_payload('quantity',source,'J_Apm',{'J'});
w=drd_farfield.core.direct_precision_payload('quantity',source,'dS_m2',{'dS'});
d=drd_farfield.core.direct_precision_payload('quantity',target,'direction_xyz',{'direction'});
r=drd_farfield.core.direct_precision_payload('quantity',target,'observation_radius_m',{'observation_radius'},1);
f=drd_farfield.core.direct_precision_payload('quantity',phys,'f',{});
k=drd_farfield.core.direct_precision_payload('quantity',phys,'k',{});
mu=drd_farfield.core.direct_precision_payload('quantity',phys,'mu_0',{});
eta=drd_farfield.core.direct_precision_payload('quantity',phys,'eta_0_imp',{});
ns=xyz.value_size(1); nt=d.value_size(1);
assert(isequal(xyz.value_size,[ns,3]) && isequal(j.value_size,[ns,3]) && prod(w.value_size)==ns, ...
    'farfield_from_currents:Source','Source arrays must be matching N-by-3 coordinates/currents and N areas.');
assert(isequal(d.value_size,[nt,3]),'farfield_from_currents:Directions','Directions must be N-by-3.');
for a={xyz,w,d,r,f,k,mu,eta}
    assert(~any(a{1}.imag_components(:)),'farfield_from_currents:RealInput','Geometry and physical scalars must be real.');
end
for a={r,f,k,mu,eta}
    assert(prod(a{1}.value_size)==1,'farfield_from_currents:Phys','Physical parameters and radius must be scalar.');
end
for a={w,r,f,mu,eta}
    for row=1:size(a{1}.real_components,1)
        v=drd_farfield.core.direct_scaled_arithmetic('load',a{1},row,min(n,4),'real');
        assert(v.c(1)>0,'farfield_from_currents:PositiveInput','Areas, radius, f, mu and impedance must be positive.');
    end
end
output=lower(strtrim(char(option(options,'output','at_radius'))));
assert(any(strcmp(output,{'at_radius','pattern'})),'farfield_from_currents:Output','Unknown output mode.');
inputs={xyz,j,w,d,f,k,mu,eta,r};
if strcmp(backend,'mcode_serial')
    [ep,hp,dp]=radiate(inputs,ns,nt,n,strcmp(output,'pattern'));
else
    [ep,hp,dp]=drd_farfield.core.direct_transport_native('farfield_from_currents',backend,n,bits,inputs,[ns,nt,strcmp(output,'pattern')],options);
end
ep.value_size=[nt,3]; hp.value_size=[nt,3]; dp.value_size=[nt,3];
E=drd_farfield.core.direct_precision_payload('double',ep); H=drd_farfield.core.direct_precision_payload('double',hp);
direction=drd_farfield.core.direct_precision_payload('double',dp);
field=struct('direction_xyz',direction,'time_convention','exp(+j*omega*t)', ...
    'E_precision_components',drd_farfield.core.direct_precision_payload('pack',ep,[nt,3]), ...
    'H_precision_components',drd_farfield.core.direct_precision_payload('pack',hp,[nt,3]), ...
    'direction_precision_components',drd_farfield.core.direct_precision_payload('pack',dp,[nt,3]));
if strcmp(output,'pattern')
    field.E_radiation_V=E; field.H_radiation_A=H;
    field.representation='radiation_pattern'; field.reference_origin_xyz_m=[0,0,0];
else
    field.E_Vpm=E; field.H_Apm=H;
    field.observation_radius_m=drd_farfield.core.direct_precision_payload('double',r);
    field.observation_radius_precision_components=drd_farfield.core.direct_precision_payload('pack',r,[1,1]);
    field.representation='asymptotic_field_at_radius';
end
if n==1
    legacy=drd_farfield.core.direct_precision_payload('scaled',ep);
    if ~isempty(legacy),field.E_mantissa_exponent=legacy;end
    legacy=drd_farfield.core.direct_precision_payload('scaled',hp);
    if ~isempty(legacy),field.H_mantissa_exponent=legacy;end
    field.scaled_format='BASE2_SCALED_COMPLEX_FP64';
end
info=struct('algorithm','direct','backend',backend,'precision',options.precision, ...
    'precision_bits',bits,'source_point_count',ns,'direction_count',nt, ...
    'elapsed_seconds',toc(started),'precision_propagated',true, ...
    'backend_info',struct('precision_propagated',true,'mantissa_exponent_propagated',true, ...
    'parallel_execution',strcmp(backend,'native_cpu_openmp') && nt>32 && ...
    ~strcmp(option(options,'backend',''),'native_cpu_serial') && option(options,'threads',0)~=1));
end

function [ep,hp,dp]=radiate(p,ns,nt,n,pattern)
zero=num(0,n); one=num(1,n);
ep=allocate(nt*3,n); hp=ep; dp=ep;
f=loadreal(p{5},1,n); k=loadreal(p{6},1,n);
mu=loadreal(p{7},1,n); eta=loadreal(p{8},1,n); r=loadreal(p{9},1,n);
factor={zero,neg(divide(mul(f,mu),num(2,n)))};
if ~pattern
    factor=cscale(factor,divide(one,r));
    factor=cmul(factor,drd_farfield.core.direct_scaled_arithmetic('cis',neg(mul(k,r))));
end
weighted=cell(ns,3);
for si=1:ns
    area=loadreal(p{3},si,n);
    for c=1:3
        weighted{si,c}=cscale(loadcomplex(p{2},si+ns*(c-1),n),area);
    end
end
for ti=1:nt
    direction=cell(1,3); length2=zero;
    for c=1:3
        direction{c}=loadreal(p{4},ti+nt*(c-1),n);
        length2=add(length2,mul(direction{c},direction{c}));
    end
    assert(length2.c(1)>0,'farfield_from_currents:Directions','Directions must be nonzero.');
    length=drd_farfield.core.direct_scaled_arithmetic('sqrt',length2);
    for c=1:3
        direction{c}=divide(direction{c},length);
        dp=storecomplex(dp,{direction{c},zero},ti+nt*(c-1));
    end
    sums={{zero,zero},{zero,zero},{zero,zero}};
    for si=1:ns
        dot=zero;
        for c=1:3
            dot=add(dot,mul(direction{c},loadreal(p{1},si+ns*(c-1),n)));
        end
        phase=drd_farfield.core.direct_scaled_arithmetic('cis',mul(k,dot));
        for c=1:3, sums{c}=cadd(sums{c},cmul(phase,weighted{si,c})); end
    end
    radial={zero,zero};
    for c=1:3, radial=cadd(radial,cscale(sums{c},direction{c})); end
    e=cell(1,3);
    for c=1:3
        e{c}=cmul(factor,csub(sums{c},cscale(radial,direction{c})));
        ep=storecomplex(ep,e{c},ti+nt*(c-1));
    end
    for c=1:3
        a=mod(c,3)+1; b=mod(c+1,3)+1;
        h=cscale(csub(cscale(e{b},direction{a}),cscale(e{a},direction{b})),divide(one,eta));
        hp=storecomplex(hp,h,ti+nt*(c-1));
    end
end
end
function p=allocate(rows,n)
p=struct('real_components',zeros(rows,n),'imag_components',zeros(rows,n), ...
    'real_exponent2',zeros(rows,n),'imag_exponent2',zeros(rows,n),'component_count',n);
end
function p=storecomplex(p,v,index)
r=drd_farfield.core.direct_scaled_arithmetic('store',v{1}); i=drd_farfield.core.direct_scaled_arithmetic('store',v{2});
p.real_components(index,:)=r{1}; p.real_exponent2(index,:)=r{2};
p.imag_components(index,:)=i{1}; p.imag_exponent2(index,:)=i{2};
end
function v=loadreal(p,i,n), v=drd_farfield.core.direct_scaled_arithmetic('load',p,i,n,'real'); end
function v=loadcomplex(p,i,n), v={loadreal(p,i,n),drd_farfield.core.direct_scaled_arithmetic('load',p,i,n,'imag')}; end
function v=num(a,n), v=drd_farfield.core.direct_scaled_arithmetic('number',a,n); end
function v=add(a,b), v=drd_farfield.core.direct_scaled_arithmetic('add',a,b); end
function v=sub(a,b), v=drd_farfield.core.direct_scaled_arithmetic('subtract',a,b); end
function v=mul(a,b), v=drd_farfield.core.direct_scaled_arithmetic('multiply',a,b); end
function v=divide(a,b), v=drd_farfield.core.direct_scaled_arithmetic('divide',a,b); end
function v=neg(a), v=drd_farfield.core.direct_scaled_arithmetic('negate',a); end
function v=cadd(a,b), v={add(a{1},b{1}),add(a{2},b{2})}; end
function v=csub(a,b), v={sub(a{1},b{1}),sub(a{2},b{2})}; end
function v=cscale(a,b), v={mul(a{1},b),mul(a{2},b)}; end
function v=cmul(a,b), v={sub(mul(a{1},b{1}),mul(a{2},b{2})),add(mul(a{1},b{2}),mul(a{2},b{1}))}; end
function v=option(s,k,f), v=f; if isfield(s,k), v=s.(k); end; end
