function p=vacuum_physics(p)
assert(isfield(p,'f')&&isnumeric(p.f)&&isreal(p.f)&&isscalar(p.f)&&isfinite(p.f)&&p.f>0,'A positive frequency phys.f in hertz is required.');
c=299792458;mu=1.2566370612720e-6;ep=8.854187818814e-12;eta=sqrt(mu/ep);
v=struct('c',c,'k',2*pi*p.f/c,'mu_0',mu,'epsilon_0',ep,'eps_0',ep,'lambda',c/p.f,'eta_0_imp',eta,'eta_0_admit',1/eta);
for key=fieldnames(v).'
 k=key{1};
 if isfield(p,k)&&~isempty(p.(k))
   x=p.(k);assert(isnumeric(x)&&isreal(x)&&isscalar(x)&&isfinite(x)&&abs(x-v.(k))<=2e-6*v.(k),'The BOR cluster backends require consistent free-space constants.');
 else,p.(k)=v.(k);end
end
end
