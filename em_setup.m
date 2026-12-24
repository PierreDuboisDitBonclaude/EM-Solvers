function names=em_setup()
% Add only public API folders for the current process. No persistent path changes.
root=fileparts(mfilename('fullpath'));
addpath(fullfile(root,'DUAL REFLECTOR WIZARD'));
names={'gaussian_source','green_surface_transfer','farfield_from_currents',...
    'farfield_rotational_bessel','field_combine','ptd_shore_yaghjian',...
    'swe_from_currents','swe_field','imported_swe','local_spherical_transfer',...
    'bor_mom_open_pec','bor_mom_closed_pec','bor_mom_open_cluster',...
    'bor_mom_closed_cluster','bor_mom_legendre','mom3d_legendre',...
    'mlfmm3d_legendre','panel_reflector','pec_struts'};
addpath(fullfile(root,'ANTENNA GEOMETRY'),fullfile(root,'SOLVER'),fullfile(root,'SOLVER','high_order_angular_scaled'));
for j=1:numel(names)
    folder=fullfile(root,'SOLVER',names{j});
    addpath(folder);
    assert(strcmpi(which(names{j}),fullfile(folder,[names{j} '.m'])),'Unexpected solver on search path.');
end
end
