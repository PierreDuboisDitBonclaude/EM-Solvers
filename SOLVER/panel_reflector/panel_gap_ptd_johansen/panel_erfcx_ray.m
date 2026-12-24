function f=panel_erfcx_ray(x)
% erfcx(exp(i*pi/4)*x), x>=0. Weideman, SIAM JNA (1994), doi:10.1137/0731077.
persistent a L
if isa(x,'PanelNumber'),f=un(x,'faddeeva');return;end
if isempty(a)
    n=48;m=2*n;L=sqrt(n/sqrt(2));
    t=L*tan(pi*(-m+1:m-1)'/(2*m));
    v=real(fft(fftshift([0;exp(-t.^2).*(L^2+t.^2)])))/(2*m);
    a=flipud(v(2:n+1));
end
z=exp(1i*pi/4)*x;den=L+z;
f=(2*polyval(a,(L-z)./den)./den+1/sqrt(pi))./den;
end
