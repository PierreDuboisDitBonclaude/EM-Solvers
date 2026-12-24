function [field,info] = green_precision_mcode_core(source,target,phys,options,precision)
%GREEN_PRECISION_MCODE_CORE Independent scaled real/complex Green and ring physics.
started=tic;
analysis_only=strcmp(option(options,'operation','field'),'mode_spectrum');
limbs=1;
if strcmp(precision,'double_double'), limbs=2; end
if strcmp(precision,'quad_double'), limbs=4; end
N=@(v) drd_green.core.green_scaled_arithmetic('number',v,limbs);
P=drd_green.core.green_scaled_arithmetic('pi',limbs);
zero=N(0); one=N(1); two=N(2); four=N(4);
p=drd_green.core.green_parameter_payloads(source,target,phys,options);
sx=unpack(p.source_xyz); tx=unpack(p.target_xyz);
sw=unpack(p.source_weight); tw=unpack(p.target_weight);
normal=unpack(p.normal); origin=unpack(p.origin); rotation=unpack(p.rotation);
frequency=read(p.frequency,1); k=read(p.wave_number,1); mu=read(p.permeability,1);
ns=size(sx,1); nt=size(tx,1);
for wi=1:numel(sw)
    assert(positive(sw{wi}),'green_surface_transfer:Source','Source weights must be positive.');
end
jp=drd_green.core.green_current_payload(source);
if isempty(jp), jp=source.J_Apm; end
jp=drd_green.core.green_precision_payload('read',jp);
J=cell(ns,3);
for i=1:ns*3
    J{i}=C(read(jp,i),drd_green.core.green_scaled_arithmetic('load',jp,i,limbs,'imag'));
end
ce=option(options,'calculate_electric',false);
ch=option(options,'calculate_magnetic',true);
cj=option(options,'calculate_current',true);
algorithm=option(options,'algorithm','direct');
selected=[];
if strcmp(algorithm,'direct')
    [E,H]=direct(sx,sw,J,tx);
else
    for ri=1:3
        for rj=1:3
            rd=zero;
            for rc=1:3, rd=add(rd,mul(rotation{rc,ri},rotation{rc,rj})); end
            assert(~positive(sub(absolute(sub(rd,N(ri==rj))),N(1e-10))), ...
                'green_surface_transfer:ModalCoordinates','Modal rotation must be orthonormal.');
        end
    end
    rd=add(sub(mul(rotation{1,1},sub(mul(rotation{2,2},rotation{3,3}),mul(rotation{2,3},rotation{3,2}))), ...
        mul(rotation{1,2},sub(mul(rotation{2,1},rotation{3,3}),mul(rotation{2,3},rotation{3,1})))), ...
        mul(rotation{1,3},sub(mul(rotation{2,1},rotation{3,2}),mul(rotation{2,2},rotation{3,1}))));
    assert(positive(rd),'green_surface_transfer:ModalCoordinates','Modal rotation must be proper.');
    s=surface(sx,sw,source.ring_id);
    if ~analysis_only,t=surface(tx,tw,target.ring_id);end
    minimum=min(s.count);
    modes=-floor(minimum/2):ceil(minimum/2)-1;
    if analysis_only&&~isempty(option(options,'m_values',[]))
        assert(all(ismember(options.m_values,modes)),'Mode exceeds Nyquist range.');modes=options.m_values(:).';
    end
    coeff=cell(s.nr,3,numel(modes));
    for m=1:numel(modes)
        for r=1:s.nr
            sumv={cz(),cz(),cz()};
            for i=find(s.ring==r).'
                current=cyl(rotate(J(i,:),false),s.phi{i},false);
                phase=cis(mul(N(-modes(m)),s.phi{i}));
                for c=1:3, sumv{c}=ca(sumv{c},cm(current{c},phase)); end
            end
            for c=1:3, coeff{r,c,m}=cs(sumv{c},div(one,N(s.count(r)))); end
        end
    end
    selected=option(options,'m_values',[]);
    if isempty(selected)||analysis_only
        energy=cell(size(modes)); maximum=zero;
        for m=1:numel(modes)
            energy{m}=zero;
            for r=1:s.nr
                for c=1:3
                    z=coeff{r,c,m};
                    energy{m}=add(energy{m},mul(s.area{r},add(mul(z.r,z.r),mul(z.i,z.i))));
                end
            end
            if positive(sub(energy{m},maximum)), maximum=energy{m}; end
        end
        if analysis_only
            values=cell(numel(modes),1);for mi=1:numel(modes),values{mi}=C(energy{mi},zero);end
            payload=pack(values);field=struct();
            info=struct('operation','mode_spectrum','backend','mcode_serial','precision',precision, ...
                'elapsed_seconds',toc(started),'mode_spectrum',struct('m_values',modes, ...
                'energy',payload,'meaning','area_weighted_current_spectrum'));return;
        end
        if ~any(maximum.c), selected=0;
        else
            threshold=mul(maximum,N(option(options,'mode_relative_energy_tolerance',1e-12)));
            for m=1:numel(modes)
                if ~negative(sub(energy{m},threshold)), selected(end+1)=modes(m); end
            end
        end
    end
    assert(all(ismember(selected,modes)),'green_surface_transfer:ModalModes','Mode exceeds the discrete Nyquist range.');
    [kx,kw,kphi,kring]=quadrature(s,sx,sw);
    nk=size(kx,1);
    E=repmat({cz()},nt,3); H=E;
    for mode=selected(:).'
        mi=find(modes==mode,1); current=cell(nk,3);
        for i=1:nk
            phase=cis(mul(N(mode),kphi{i}));
            v=cell(1,3);
            for c=1:3, v{c}=cm(coeff{kring(i),c,mi},phase); end
            current(i,:)=rotate(cyl(v,kphi{i},true),true);
        end
        [em,hm]=direct(kx,kw,current,tx(t.first,:));
        for r=1:t.nr
            phi=t.phi{t.first(r)}; phase=cis(mul(N(-mode),phi));
            ee=cyl(rotate(em(r,:),false),phi,false);
            hh=cyl(rotate(hm(r,:),false),phi,false);
            for c=1:3, em{r,c}=cm(ee{c},phase); hm{r,c}=cm(hh{c},phase); end
        end
        for i=1:nt
            phase=cis(mul(N(mode),t.phi{i}));
            ee=cell(1,3); hh=ee;
            for c=1:3
                ee{c}=cm(em{t.ring(i),c},phase); hh{c}=cm(hm{t.ring(i),c},phase);
            end
            ee=rotate(cyl(ee,t.phi{i},true),true);
            hh=rotate(cyl(hh,t.phi{i},true),true);
            for c=1:3, E{i,c}=ca(E{i,c},ee{c}); H{i,c}=ca(H{i,c},hh{c}); end
        end
    end
end
current=repmat({cz()},nt,3);
if cj
    for i=1:nt
        length=root(add(add(mul(normal{i,1},normal{i,1}),mul(normal{i,2},normal{i,2})),mul(normal{i,3},normal{i,3})));
        assert(any(length.c),'green_surface_transfer:TargetNormal','Target normal must be nonzero.');
        nv=cell(1,3);
        for c=1:3, nv{c}=div(normal{i,c},length); end
        for c=1:3
            a=mod(c,3)+1; b=mod(c+1,3)+1;
            current{i,c}=cs(ct(cs(H{i,b},nv{a}),cs(H{i,a},nv{b})),two);
        end
    end
end
field=struct('xyz_m',target.xyz_m,'E_Vpm',[],'H_Apm',[],'J_Apm',[], ...
    'representation','full_finite_distance_field','illumination_model','none_all_points_evaluated', ...
    'time_convention','exp(+j*omega*t)');
values={E,H,current}; names={'E','H','J'}; enabled=[ce,ch,cj]; units={'Vpm','Apm','Apm'};
for f=1:3
    if ~enabled(f), continue; end
    payload=pack(values{f});
    field.([names{f} '_precision_components'])=payload;
    flat=drd_green.core.green_precision_payload('read',payload);
    field.([names{f} '_' units{f}])=drd_green.core.green_precision_payload('double',flat);
    if limbs==1
        scaled=drd_green.core.green_precision_payload('scaled',flat);
        if ~isempty(scaled), field.([names{f} '_mantissa_exponent'])=scaled; end
    end
end
detail=struct('geometry_precision','selected_precision','selected_m',selected, ...
    'fourier_backend','mcode_serial','synthesis_backend','mcode_serial', ...
    'reconstruction_backend','mcode_serial','precision_propagated',true);
info=struct('algorithm',algorithm,'backend','mcode_serial','precision',precision, ...
    'backend_info',detail,'elapsed_seconds',toc(started));

    function [direct_ee,direct_hh]=direct(direct_x,direct_w,direct_j,direct_t)
        direct_count=size(direct_t,1); direct_ee=repmat({cz()},direct_count,3); direct_hh=direct_ee;
        direct_factor=C(zero,neg(mul(mul(two,P),mul(frequency,mu))));
        for direct_ti=1:direct_count
            for direct_si=1:size(direct_x,1)
                direct_d=cell(1,3); direct_r2=zero;
                for direct_c=1:3, direct_d{direct_c}=sub(direct_t{direct_ti,direct_c},direct_x{direct_si,direct_c}); direct_r2=add(direct_r2,mul(direct_d{direct_c},direct_d{direct_c})); end
                if ~any(direct_r2.c), continue; end
                direct_r=root(direct_r2); direct_u=cell(1,3);
                for direct_c=1:3, direct_u{direct_c}=div(direct_d{direct_c},direct_r); end
                direct_kr=mul(k,direct_r);
                direct_phase=cs(cis(neg(direct_kr)),div(one,mul(four,P)));
                direct_g1=cs(cm(direct_phase,C(one,direct_kr)),neg(div(one,direct_r2)));
                direct_gradient=cell(1,3);
                for direct_c=1:3, direct_gradient{direct_c}=cs(direct_g1,direct_u{direct_c}); end
                for direct_c=1:3
                    direct_a=mod(direct_c,3)+1; direct_b=mod(direct_c+1,3)+1;
                    direct_hh{direct_ti,direct_c}=ca(direct_hh{direct_ti,direct_c},cs(ct(cm(direct_gradient{direct_a},direct_j{direct_si,direct_b}),cm(direct_gradient{direct_b},direct_j{direct_si,direct_a})),direct_w{direct_si}));
                end
                if ce
                    direct_g=cs(direct_phase,div(one,direct_r));
                    direct_g2=cs(cm(direct_phase,C(sub(two,mul(direct_kr,direct_kr)),mul(two,direct_kr))),div(one,mul(direct_r2,direct_r)));
                    direct_deriv=cs(direct_g1,div(one,direct_r)); direct_radial=cz();
                    for direct_c=1:3, direct_radial=ca(direct_radial,cs(direct_j{direct_si,direct_c},direct_u{direct_c})); end
                    for direct_c=1:3
                        direct_rv=cs(direct_radial,direct_u{direct_c}); direct_transverse=ct(direct_j{direct_si,direct_c},direct_rv);
                        direct_hessian=ca(cm(direct_g2,direct_rv),cm(direct_deriv,direct_transverse));
                        direct_dyadic=ca(cm(direct_g,direct_j{direct_si,direct_c}),cs(direct_hessian,div(one,mul(k,k))));
                        direct_ee{direct_ti,direct_c}=ca(direct_ee{direct_ti,direct_c},cs(direct_dyadic,direct_w{direct_si}));
                    end
                end
            end
            for direct_c=1:3, direct_ee{direct_ti,direct_c}=cm(direct_ee{direct_ti,direct_c},direct_factor); end
        end
    end
    function surface_s=surface(surface_x,surface_w,surface_ring)
        assert(numel(surface_ring)==size(surface_x,1) && all(isfinite(surface_ring)) && ...
            all(surface_ring>=1 & surface_ring<=numel(surface_ring) & surface_ring==fix(surface_ring)), ...
            'green_surface_transfer:ModalSurface','Invalid ring identifiers.');
        surface_s.ring=surface_ring(:); surface_s.nr=max(surface_ring); surface_s.count=zeros(surface_s.nr,1);
        surface_s.phi=cell(size(surface_x,1),1); surface_rho=surface_s.phi; surface_zz=surface_rho;
        surface_s.first=zeros(surface_s.nr,1); surface_s.rho=cell(surface_s.nr,1); surface_s.z=surface_s.rho; surface_s.area=surface_s.rho;
        for surface_i=1:size(surface_x,1)
            assert(positive(surface_w{surface_i}),'green_surface_transfer:ModalSurface','Surface weights must be positive.');
            surface_local={zero,zero,zero};
            for surface_c=1:3
                for surface_g=1:3, surface_local{surface_c}=add(surface_local{surface_c},mul(sub(surface_x{surface_i,surface_g},origin{surface_g}),rotation{surface_g,surface_c})); end
            end
            surface_rho{surface_i}=root(add(mul(surface_local{1},surface_local{1}),mul(surface_local{2},surface_local{2})));
            surface_zz{surface_i}=surface_local{3}; surface_phi=drd_green.core.green_scaled_arithmetic('atan2',surface_local{2},surface_local{1});
            if negative(surface_phi), surface_phi=add(surface_phi,mul(two,P)); end
            surface_s.phi{surface_i}=surface_phi;
        end
        for surface_r=1:surface_s.nr
            surface_rows=find(surface_ring==surface_r); assert(~isempty(surface_rows),'green_surface_transfer:ModalSurface','Ring IDs must be contiguous.');
            surface_s.count(surface_r)=numel(surface_rows); surface_s.first(surface_r)=surface_rows(1);
            surface_rr=zero; surface_z=zero; surface_area=zero;
            for surface_i=surface_rows(:).'
                surface_rr=add(surface_rr,surface_rho{surface_i}); surface_z=add(surface_z,surface_zz{surface_i}); surface_area=add(surface_area,surface_w{surface_i});
                if negative(sub(surface_s.phi{surface_i},surface_s.phi{surface_s.first(surface_r)})), surface_s.first(surface_r)=surface_i; end
            end
            surface_s.rho{surface_r}=div(surface_rr,N(numel(surface_rows))); surface_s.z{surface_r}=div(surface_z,N(numel(surface_rows))); surface_s.area{surface_r}=surface_area;
            surface_scale=one;
            for surface_a={absolute(surface_s.rho{surface_r}),absolute(surface_s.z{surface_r})}
                if positive(sub(surface_a{1},surface_scale)), surface_scale=surface_a{1}; end
            end
            surface_tol=mul(surface_scale,N(option(options,'geometry_tolerance',1e-9)));
            for surface_i=surface_rows(:).'
                assert(~positive(sub(absolute(sub(surface_rho{surface_i},surface_s.rho{surface_r})),surface_tol)) && ...
                    ~positive(sub(absolute(sub(surface_zz{surface_i},surface_s.z{surface_r})),surface_tol)), ...
                    'green_surface_transfer:ModalSurface','Surface is not axisymmetric.');
                surface_wscale=absolute(surface_w{surface_i});
                if negative(sub(surface_wscale,one)), surface_wscale=one; end
                assert(~positive(sub(absolute(sub(surface_w{surface_i},div(surface_area,N(numel(surface_rows))))),mul(N(1e-10),surface_wscale))), ...
                    'green_surface_transfer:ModalSurface','Ring weights must be uniform.');
            end
            % Rank angles using selected values; binary64 ordering is not authoritative.
            for surface_i=surface_rows(:).'
                surface_rank=0;
                for surface_j=surface_rows(:).'
                    surface_delta=sub(surface_s.phi{surface_j},surface_s.phi{surface_i});
                    if negative(surface_delta) || (~any(surface_delta.c) && surface_j<surface_i)
                        surface_rank=surface_rank+1;
                    end
                end
                surface_expected=add(surface_s.phi{surface_s.first(surface_r)},div(mul(mul(two,P),N(surface_rank)),N(numel(surface_rows))));
                surface_cs=drd_green.core.green_scaled_arithmetic('cis',sub(surface_s.phi{surface_i},surface_expected));
                surface_error=drd_green.core.green_scaled_arithmetic('atan2',surface_cs{2},surface_cs{1});
                assert(~positive(sub(absolute(surface_error),N(1e-10))), ...
                    'green_surface_transfer:ModalSurface','Ring azimuth sampling must be uniform.');
            end
        end
    end
    function [quadrature_x,quadrature_w,quadrature_phi,quadrature_ring]=quadrature(quadrature_s,quadrature_original,quadrature_weight)
        quadrature_count=option(options,'kernel_phi_count',[]);
        if isempty(quadrature_count), quadrature_x=quadrature_original; quadrature_w=quadrature_weight; quadrature_phi=quadrature_s.phi; quadrature_ring=quadrature_s.ring; return; end
        if isscalar(quadrature_count), quadrature_count=repmat(quadrature_count,quadrature_s.nr,1); end
        assert(numel(quadrature_count)==quadrature_s.nr && all(quadrature_count>=3 & quadrature_count==fix(quadrature_count)), ...
            'green_surface_transfer:ModalKernelPhi','Invalid kernel sample quadrature_count.');
        quadrature_x=cell(sum(quadrature_count),3); quadrature_w=cell(sum(quadrature_count),1); quadrature_phi=quadrature_w; quadrature_ring=zeros(sum(quadrature_count),1); quadrature_i=0;
        for quadrature_r=1:quadrature_s.nr
            for quadrature_az=0:quadrature_count(quadrature_r)-1
                quadrature_i=quadrature_i+1; quadrature_phi{quadrature_i}=div(mul(mul(two,P),N(quadrature_az)),N(quadrature_count(quadrature_r))); quadrature_ring(quadrature_i)=quadrature_r;
                quadrature_csn=drd_green.core.green_scaled_arithmetic('cis',quadrature_phi{quadrature_i});
                quadrature_local={mul(quadrature_s.rho{quadrature_r},quadrature_csn{1}),mul(quadrature_s.rho{quadrature_r},quadrature_csn{2}),quadrature_s.z{quadrature_r}};
                for quadrature_g=1:3
                    quadrature_x{quadrature_i,quadrature_g}=origin{quadrature_g};
                    for quadrature_c=1:3, quadrature_x{quadrature_i,quadrature_g}=add(quadrature_x{quadrature_i,quadrature_g},mul(quadrature_local{quadrature_c},rotation{quadrature_g,quadrature_c})); end
                end
                quadrature_w{quadrature_i}=div(quadrature_s.area{quadrature_r},N(quadrature_count(quadrature_r)));
            end
        end
    end
    function rotate_out=rotate(rotate_v,rotate_global_direction)
        rotate_out={cz(),cz(),cz()};
        for rotate_c=1:3
            for rotate_g=1:3
                if rotate_global_direction, rotate_factor=rotation{rotate_c,rotate_g}; else, rotate_factor=rotation{rotate_g,rotate_c}; end
                rotate_out{rotate_c}=ca(rotate_out{rotate_c},cs(rotate_v{rotate_g},rotate_factor));
            end
        end
    end
    function cyl_out=cyl(cyl_v,cyl_phi,cyl_cartesian)
        cyl_sc=drd_green.core.green_scaled_arithmetic('cis',cyl_phi); cyl_c=cyl_sc{1}; cyl_s=cyl_sc{2};
        if cyl_cartesian
            cyl_out={ct(cs(cyl_v{1},cyl_c),cs(cyl_v{2},cyl_s)),ca(cs(cyl_v{1},cyl_s),cs(cyl_v{2},cyl_c)),cyl_v{3}};
        else
            cyl_out={ca(cs(cyl_v{1},cyl_c),cs(cyl_v{2},cyl_s)),ct(cs(cyl_v{2},cyl_c),cs(cyl_v{1},cyl_s)),cyl_v{3}};
        end
    end
    function unpack_v=unpack(unpack_q)
        unpack_v=cell(unpack_q.value_size);
        assert(~any(unpack_q.imag_components(:)),'green_surface_transfer:Parameter','Physical parameters must be real.');
        for unpack_ii=1:numel(unpack_v), unpack_v{unpack_ii}=read(unpack_q,unpack_ii); end
    end
    function read_v=read(read_q,read_i), read_v=drd_green.core.green_scaled_arithmetic('load',read_q,read_i,limbs,'real'); end
    function pack_q=pack(pack_v)
        pack_shape=size(pack_v); pack_q=struct('real_components',zeros([pack_shape,limbs]), ...
            'imag_components',zeros([pack_shape,limbs]),'real_exponent2',zeros([pack_shape,limbs]), ...
            'imag_exponent2',zeros([pack_shape,limbs]),'component_count',limbs,'value_size',pack_shape);
        for pack_ii=1:numel(pack_v)
            for pack_part={'real','imag'}
                pack_a=pack_v{pack_ii}.r; if strcmp(pack_part{1},'imag'), pack_a=pack_v{pack_ii}.i; end
                pack_data=drd_green.core.green_scaled_arithmetic('store',pack_a);
                for pack_l=1:limbs
                    pack_q.([pack_part{1} '_components'])(pack_ii+numel(pack_v)*(pack_l-1))=pack_data{1}(pack_l);
                    pack_q.([pack_part{1} '_exponent2'])(pack_ii+numel(pack_v)*(pack_l-1))=pack_data{2}(pack_l);
                end
            end
        end
    end
    function c_z=C(c_r,c_i), c_z=struct('r',c_r,'i',c_i); end
    function c_z=cz(), c_z=C(zero,zero); end
    function c_z=ca(a,b), c_z=C(add(a.r,b.r),add(a.i,b.i)); end
    function c_z=ct(a,b), c_z=C(sub(a.r,b.r),sub(a.i,b.i)); end
    function c_z=cm(a,b), c_z=C(sub(mul(a.r,b.r),mul(a.i,b.i)),add(mul(a.r,b.i),mul(a.i,b.r))); end
    function c_z=cs(a,b), c_z=C(mul(a.r,b),mul(a.i,b)); end
    function c_z=cis(a), v=drd_green.core.green_scaled_arithmetic('cis',a); c_z=C(v{1},v{2}); end
    function add_v=add(add_a,add_b), add_v=drd_green.core.green_scaled_arithmetic('add',add_a,add_b); end
    function sub_v=sub(sub_a,sub_b), sub_v=drd_green.core.green_scaled_arithmetic('subtract',sub_a,sub_b); end
    function mul_v=mul(mul_a,mul_b), mul_v=drd_green.core.green_scaled_arithmetic('multiply',mul_a,mul_b); end
    function div_v=div(div_a,div_b), div_v=drd_green.core.green_scaled_arithmetic('divide',div_a,div_b); end
    function root_v=root(root_a), root_v=drd_green.core.green_scaled_arithmetic('sqrt',root_a); end
    function neg_v=neg(neg_a), neg_v=drd_green.core.green_scaled_arithmetic('negate',neg_a); end
    function negative_v=negative(negative_a), negative_v=negative_a.c(1)<0; end
    function positive_v=positive(positive_a), positive_v=positive_a.c(1)>0; end
    function neg_v=absolute(neg_a), neg_v=neg_a; if negative(neg_a), neg_v=neg(neg_a); end, end
end
function v=option(s,n,d)
v=d; if isfield(s,n) && ~isempty(s.(n)), v=s.(n); end
end
