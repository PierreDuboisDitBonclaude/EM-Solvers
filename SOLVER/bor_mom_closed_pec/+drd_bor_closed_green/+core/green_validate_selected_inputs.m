function green_validate_selected_inputs(source,target,phys,options,precision)
%GREEN_VALIDATE_SELECTED_INPUTS Validate before entering compiled adapters.
if strcmp(precision,'fp64_compat'), return; end
required={'xyz_m','J_Apm','dS_m2'};
if ~isstruct(source) || ~all(isfield(source,required)) || ...
        isempty(source.xyz_m) || size(source.xyz_m,2)~=3 || ...
        ~isreal(source.xyz_m) || ~isreal(source.dS_m2) || ...
        issparse(source.xyz_m) || issparse(source.J_Apm) || issparse(source.dS_m2) || ...
        ~isequal(size(source.xyz_m),size(source.J_Apm)) || ...
        (~precise(source,'xyz_m') && any(~isfinite(source.xyz_m(:)))) || ...
        numel(source.dS_m2)~=size(source.xyz_m,1) || ...
        (~precise(source,'dS_m2') && (any(~isfinite(source.dS_m2(:))) || any(source.dS_m2(:)<=0)))
    error('green_surface_transfer:Source','Invalid source arrays.');
end
if ~isstruct(target) || ~isfield(target,'xyz_m') || isempty(target.xyz_m) || ...
        size(target.xyz_m,2)~=3 || (~precise(target,'xyz_m') && any(~isfinite(target.xyz_m(:))))
    error('green_surface_transfer:Target','Invalid target coordinates.');
end
if ~isreal(target.xyz_m) || issparse(target.xyz_m)
    error('green_surface_transfer:Target','Target coordinates must be full real arrays.');
end
cj=true; ch=true;
if isfield(options,'calculate_current'), cj=options.calculate_current; end
if isfield(options,'calculate_magnetic'), ch=options.calculate_magnetic; end
if ~isscalar(cj) || ~isscalar(ch) || (cj && ~ch)
    error('green_surface_transfer:Options','Current output requires magnetic output.');
end
if cj && (~isfield(target,'normal_xyz') || ...
        ~isequal(size(target.normal_xyz),size(target.xyz_m)) || ...
        ~isreal(target.normal_xyz) || issparse(target.normal_xyz) || ...
        (~precise(target,'normal_xyz') && ...
        (any(~isfinite(target.normal_xyz(:))) || any(max(abs(target.normal_xyz),[],2)==0))))
    error('green_surface_transfer:TargetNormal','Current output requires finite nonzero normals.');
end
if ~isstruct(phys) || ~all(isfield(phys,{'f','k','mu_0'})) || ...
        ~isscalar(phys.f) || ~isscalar(phys.k) || ~isscalar(phys.mu_0) || ...
        ~isreal([phys.f,phys.k,phys.mu_0]) || ...
        (~precise(phys,'f') && ~isfinite(phys.f)) || ...
        (~precise(phys,'k') && ~isfinite(phys.k)) || ...
        (~precise(phys,'mu_0') && ~isfinite(phys.mu_0))
    error('green_surface_transfer:Phys','Finite real scalar f, k and mu_0 are required.');
end
algorithm='direct'; if isfield(options,'algorithm'), algorithm=options.algorithm; end
if strcmp(algorithm,'direct')
    if ~precise(source,'xyz_m') && ~precise(target,'xyz_m')
        coincident=any(ismember(source.xyz_m,target.xyz_m,'rows'));
    else
        a=drd_bor_closed_green.core.green_precision_payload('quantity',source,'xyz_m',{},[]);
        b=drd_bor_closed_green.core.green_precision_payload('quantity',target,'xyz_m',{},[]);
        ns=size(source.xyz_m,1); nt=size(target.xyz_m,1); coincident=false;
        for row=1:ns
            candidates=(1:nt).';
            for column=0:2
                same=drd_bor_closed_green.core.green_precision_payload('compare',a,row+column*ns,b,candidates+column*nt)==0;
                candidates=candidates(same);
                if isempty(candidates), break; end
            end
            if ~isempty(candidates), coincident=true; break; end
        end
    end
    if coincident
        error('green_surface_transfer:CoincidentPoints', ...
            'Selected-precision direct Green evaluation requires distinct source and target points.');
    end
end
end

function value=precise(s,name)
value=isfield(s,[name '_precision_components']) || isfield(s,[name '_mantissa_exponent']);
end
