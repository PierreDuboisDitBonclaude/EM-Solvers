function gaussian_validate_selected_inputs(p,source,target,options)
%GAUSSIAN_VALIDATE_SELECTED_INPUTS Common predicates on authoritative real payloads.
sgn=@(value) drd_boc_closed_gaussian.core.gaussian_precision_payload('sign',value);
if sgn(p.k)<=0 || sgn(p.eta)<=0
    error('gaussian_source:Phys','Wave number and impedance must be positive.');
end
limit=drd_boc_closed_gaussian.core.gaussian_precision_payload('read',180);
if sgn(p.angle)<=0 || drd_boc_closed_gaussian.core.gaussian_precision_payload('compare',p.angle,1,limit,1)>=0
    error('gaussian_source:Source','Taper angle must lie strictly between 0 and 180 degrees.');
end
if sgn(p.power)<0
    error('gaussian_source:Source','Radiated power must be nonnegative.');
end
% Check the rotation tolerance with exact products of transported binary limbs.
for column=0:2
    for other=column:2
        parts=-(column==other); exponents=0;
        for row=1:3
            a=p.rotation.real_components(row+3*column,:);
            ae=p.rotation.real_exponent2(row+3*column,:);
            b=p.rotation.real_components(row+3*other,:);
            be=p.rotation.real_exponent2(row+3*other,:);
            for ai=find(a~=0)
                for bi=find(b~=0)
                    [am,as]=log2(a(ai)); [bm,bs]=log2(b(bi));
                    [hi,lo]=product(am,bm);
                    parts=[parts,hi,lo]; %#ok<AGROW>
                    exponents=[exponents,ae(ai)+be(bi)+as+bs,ae(ai)+be(bi)+as+bs]; %#ok<AGROW>
                end
            end
        end
        if drd_boc_closed_gaussian.core.gaussian_precision_payload('sum_sign',[parts,-1e-8],[exponents,0])>0 || ...
                drd_boc_closed_gaussian.core.gaussian_precision_payload('sum_sign',[-parts,-1e-8],[exponents,0])>0
            error('gaussian_source:Source','Source rotation must be orthonormal within 1e-8 per entry.');
        end
    end
end
[~,~,current]=drd_boc_closed_gaussian.core.gaussian_precision_options(source,target,options);
if current && any(all(sgn(p.normal)==0,2))
    error('gaussian_source:TargetNormal','Current output requires a nonzero normal at every target.');
end
n=p.xyz.value_size(1); coincident=true(n,1);
for column=0:2
    coincident=coincident & drd_boc_closed_gaussian.core.gaussian_precision_payload('compare',p.xyz,(1:n).'+column*n,p.position,column+1)==0;
end
if any(coincident)
    error('gaussian_source:Radius','The evaluation point coincides with the feed origin.');
end
end

function [hi,lo]=product(a,b)
% Normalized mantissas keep Dekker splitting away from overflow/underflow.
splitter=134217729;
ac=splitter*a; ah=ac-(ac-a); al=a-ah;
bc=splitter*b; bh=bc-(bc-b); bl=b-bh;
hi=a*b; lo=((ah*bh-hi)+ah*bl+al*bh)+al*bl;
end
