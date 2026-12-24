function f=strut_incident(s,x,p)
% Coordinate convention: positions, vectors and propagation directions in the set frame.
if isfield(s,'k'),assert(abs(s.k-p.k)<=5e-8*p.k,'The source and strut frequency differ.');end
switch s.kind
case {'plane_wave','pwe'}
    d=s.direction;E0=s.E0;
    assert(isequal(size(d),size(E0))&&size(d,2)==3&&isreal(d)&&all(isfinite(d(:)))&&all(isfinite(E0(:)))&&all(abs(sum(d.^2,2)-1)<1e-9));
    assert(all(abs(sum(d.*E0,2))<=1e-10*sqrt(sum(abs(E0).^2,2))),'Each plane wave must be transverse.');
    origin=zeros(1,3);if isfield(s,'origin_m'),origin=s.origin_m;end
    H0=cross(d,E0,2)/p.eta_0_imp;E=complex(zeros(size(x)));H=E;
    if size(d,1)>1&&isfield(p,'strut_backend')&&~strcmp(p.strut_backend,'mcode_serial')
        folder=fullfile(fileparts(mfilename('fullpath')),'transport');rt='matlab';if exist('OCTAVE_VERSION','builtin'),rt='octave';end
        addpath(fullfile(folder,rt));if ispc&&strcmp(rt,'matlab')
            bin=fullfile(getenv('ProgramFiles'),'GNU Octave','Octave-10.3.0','mingw64','bin');
            if isempty(strfind(lower(getenv('PATH')),lower(bin))),setenv('PATH',[bin pathsep getenv('PATH')]);end
        end
        kernel='';fn='strut_spectrum_cpu';
        if strcmp(p.strut_backend,'cuda'),fn='strut_spectrum';kernel=fullfile(folder,'strut_spectrum.ptx');end
        assert(exist(fn,'file')==3,'Build the selected spectrum backend (transport/build_windows.py).');
        amp=[E0 H0];[re,im]=feval(fn,x-origin,d,real(amp),imag(amp),p.k,kernel);eh=complex(re,im);E=eh(:,1:3);H=eh(:,4:6);
    else
        block=max(1,floor(400000/size(d,1)));
        for i=1:block:size(x,1)
            j=i:min(i+block-1,size(x,1));
            a=exp(-1i*p.k*((x(j,:)-origin)*d.'));E(j,:)=a*E0;H(j,:)=a*H0;
        end
    end
    f=struct('E',E,'H',H);
case 'callback',f=s.evaluate(x);
case {'gaussian','currents','outgoing_swe','regular_swe'}
    names={'gaussian','currents','outgoing_swe','regular_swe'};solvers={'gaussian_source','green_surface_transfer','swe_field','local_spherical_transfer'};
    api=solvers{find(strcmp(s.kind,names),1)};
    if isempty(which(api)),addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))),api));end
    o=s.options;o.calculate_current=false;o.calculate_electric=true;o.calculate_magnetic=true;
    o.operation='near';if strcmp(s.kind,'gaussian'),o.evaluation='near';end
    if strcmp(s.kind,'outgoing_swe')
        assert(isfield(s,'center_m')&&isfield(s,'source_radius_m')&&all(sqrt(sum((x-s.center_m).^2,2))>s.source_radius_m),'Targets inside the outgoing SWE source sphere.');
    elseif strcmp(s.kind,'regular_swe')
        assert(isfield(s,'certified_radius_m')&&isscalar(s.certified_radius_m)&&s.certified_radius_m>0&& ...
            all(sqrt(sum((x-o.expansion.center_xyz_m).^2,2))<s.certified_radius_m),'Targets outside the certified source-free sphere.');
        assert(strcmp(o.backend,'mcode_serial')&&strcmp(o.precision,'fp64_compat'),'Regular SWE on arbitrary inclined targets: use the portable FP64 M-file illumination.');
    end
    a=feval(api,s.source,struct('xyz_m',x),p,o);f=struct('E',a.E_Vpm,'H',a.H_Apm);
otherwise,error('Struts:Source','Unsupported incident field.');
end
assert(isequal(size(f.E),size(x))&&isequal(size(f.H),size(x))&&all(isfinite(f.E(:)))&&all(isfinite(f.H(:))),'Expected finite Cartesian E and H in SI.');
end
