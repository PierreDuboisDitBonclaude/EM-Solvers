function f=panel_plane_wave(xyz,frequency_hz,ki,polarization)
% exp(+i omega t); polarization is the complex E amplitude at the origin.
assert(isreal(ki)&&numel(ki)==3&&norm(ki)>0&&all(isfinite(ki(:))));
ki=reshape(ki,1,3)/norm(ki); pol=reshape(polarization,1,3);eta=4*pi*1e-7*299792458;
assert(all(isfinite(pol))&&norm(pol)>0&&abs(sum(pol.*ki))<1e-12*norm(pol),'Plane-wave polarization must be transverse.');
f.E=exp(-2i*pi*frequency_hz/299792458*(xyz*ki.')).*pol;
f.ki=repmat(ki,size(xyz,1),1);f.H=cross(f.ki,f.E,2)/eta;
end
