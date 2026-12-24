function w=panel_polarization(theta,phi,basis)
% Complex row analysers: projection is sum(E .* w,2), without conjugating w.
theta=theta(:);et=[cosd(theta).*cosd(phi) cosd(theta).*sind(phi) -sind(theta)];
ep=repmat([-sind(phi) cosd(phi) 0],numel(theta),1);
switch basis
    case 'linear',w=struct('co',et*cosd(phi)-ep*sind(phi),'cross',et*sind(phi)+ep*cosd(phi));
    case 'circular',w=struct('co',(et+1i*ep)/sqrt(2),'cross',(et-1i*ep)/sqrt(2));
    otherwise,error('Unknown cut polarization.');
end
end
