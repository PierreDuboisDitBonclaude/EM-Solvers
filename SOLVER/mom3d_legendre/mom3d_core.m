function [out,info]=mom3d_core(src,target,phys,opts,fast)
% Common Galerkin discretization. fast is an optional kernel-matvec provider.
o=options(opts);info=struct('formulation','PEC 3D Legendre Galerkin EFIE','backend',o.backend,'precision',o.precision);
if strcmp(o.operation,'defaults'),out=o;return;end
if strcmp(o.operation,'singular_reference'),out=@singular_reference;return;end
if isempty(fast)&&strcmp(o.operation,'solve')&&(strcmp(o.translation_method,'plane_wave')||o.left_overlap_lu||o.inner_near_steps>0)
    error('MoM3D:MultipoleOnly','Plane-wave translation and flexible near iteration require the multilevel 3D Legendre FMM solver.');
end
limit=o.native_threads;if strcmp(o.backend,'mcode_serial'),limit=1;end
if limit>0
    if ~exist('OCTAVE_VERSION','builtin')
        previous_threads=maxNumCompThreads;limit=min(limit,previous_threads);
        if limit<previous_threads,maxNumCompThreads(limit);threads_cleanup=onCleanup(@()maxNumCompThreads(previous_threads));end
        info.blas_threads=limit;
    elseif exist('mom3d_green_mex','file')==3
        previous_threads=mom3d_green_mex('blas_threads',0);
        if previous_threads>0
            limit=min(limit,previous_threads);
            if limit<previous_threads,reset_blas(limit);threads_cleanup=onCleanup(@()reset_blas(previous_threads));end
            info.blas_threads=limit;
        else,info.blas='system_BLAS';end
    else,info.blas='system_BLAS_set_OPENBLAS_NUM_THREADS_before_launch';end
    if isfield(info,'blas_threads')
        info.blas='explicit_host_thread_limit';if limit==1,info.blas='limited_to_one';end
    end
end
if isfield(src,'solution')&&any(strcmp(o.operation,{'currents','farfield'}))
    s=src.solution;out=observe(s,target,o.operation,o.far_q);return;
end
assert(isfield(phys,'f')&&isscalar(phys.f)&&isfinite(phys.f)&&phys.f>0,'Expected positive frequency in Hz.');
eta=4*pi*1e-7*299792458;k=2*pi*phys.f/299792458;
if isfield(phys,'k'),assert(abs(phys.k/k-1)<1e-6,'This solver requires free space.');end
if isfield(phys,'eta_0_imp'),assert(abs(phys.eta_0_imp/eta-1)<1e-6,'This solver requires free-space impedance.');end
phys.k=k;phys.eta_0_imp=eta;
sig=2*strcmp(o.time_convention,'exp(+iwt)')-1;
P={};if isfield(src,'patches'),P=src.patches;end
if isfield(src,'members')
    for i=1:numel(src.members)
        m=src.members{i};if any(cellfun(@(p)isequal(p.owner,m.id),P)),error('MoM3D:Member','Duplicate member ID.');end
        nr=o.radial_segments;np=o.azimuth_sectors;
        if isfield(m,'radial_segments'),nr=m.radial_segments;end;if isfield(m,'azimuth_sectors'),np=m.azimuth_sectors;end
        if isfield(m,'aperture'),new=mom3d_geometry('aperture',m.aperture,m.frame,nr,np,o.geometry_order);
        else,new=mom3d_geometry('reflector',m,nr,np,o.geometry_order);end
        P=[P new]; %#ok<AGROW>
    end
end
assert(~isempty(P),'Select one or more geometry members or import a mesh.');
for f=1:numel(P)
    if isfield(P{f},'p_uv')
        v=P{f}.p_uv;assert(isnumeric(v)&&isreal(v)&&numel(v)==2&&all(isfinite(v(:))&v(:)==fix(v(:))&v(:)>=1&v(:)<=12),'Expected two local integer current orders in [1,12].');
        P{f}.p_uv=double(reshape(v,1,2));P{f}.p=max(P{f}.p_uv);
    elseif ~isfield(P{f},'p'),P{f}.p=o.basis_order;end
end
history={};previous=[];pass=0;
notify=@(s)fprintf('%s\n',s);live=isfield(src,'progress')&&isa(src.progress,'function_handle');
if live,notify=src.progress;end
if o.adaptive&&strcmp(o.operation,'solve'),assert(isstruct(target)&&isfield(target,'direction_xyz')&&~isempty(target.direction_xyz),'Adaptive far-field convergence needs observation directions.');end
if o.adaptive&&strcmp(o.refinement,'tree'),assert(~isempty(fast)&&~o.force_direct,'Tree refinement needs the fast operator with active tree.');end
for stage=1:o.max_stages
    clock=tic;T=topology(P);N=T.n;assert(N>0,'No active current unknowns: refine mesh or increase basis order.');
    if strcmp(o.operation,'mesh'),out=struct('patches',{P},'topology',T);return;end
    if strcmp(o.operation,'operator_parts')
        assert(~o.adaptive&&o.regular_quadrature_target==0,'Operator snapshot requires a fixed mesh and explicit quadrature.');
        check_work(P,T,o,true);Q=cloud(P,T,o);b=rhs(Q,src,phys,sig);[C,An,profile]=corrections(P,T,Q,k,sig,o,true);
        out=struct('point_xyz',Q.xyz,'B',{Q.B},'rhs',b,'near',An,'correction',C,'equation_xyz',row_centers(Q,1:N), ...
            'factor',1i*sig*k*eta,'k',k,'sig',sig,'unknowns',N,'near_profile',profile);return;
    end
    if strcmp(o.operation,'verify_currents')
        assert(isempty(fast)&&~o.adaptive,'Current verification uses the fixed, uncompressed direct operator.');
        assert(isfield(src,'test_currents')&&isnumeric(src.test_currents)&&ismatrix(src.test_currents)&& ...
            size(src.test_currents,1)==N&&~isempty(src.test_currents)&&all(isfinite(src.test_currents(:))),'Expected a finite N-by-K current matrix in the same basis.');
        check_work(P,T,o,true);Q=cloud(P,T,o);b=rhs(Q,src,phys,sig);C=corrections(P,T,Q,k,sig,o);
        out=verify_all_rows(Q,C,src.test_currents,b,k,sig,eta,o);return;
    end
    plan=[];
    if strcmp(o.operation,'quadrature_plan')||o.regular_quadrature_target>0
        assert(o.regular_quadrature_target>0,'Choose a positive regular_quadrature_target for a quadrature plan.');
        floors=integration_orders(P,o);plan=mom3d_regular_plan(P,T,k,sig,o,@rule,@local,@block,floors.uv);
        if strcmp(o.operation,'quadrature_plan'),out=plan;return;end
        if ~plan.accepted,error('MoM3D:RegularQuadrature','Regular block check failed (%s, tested through order %d). Increase max_quadrature or refine the surface.',plan.status,plan.last_order);end
        o.q=plan.selected_order;o.near_q=max(o.near_q,o.q);o.self_q=max(o.self_q,o.near_q);
        if live||o.progress_interval>0,notify(sprintf('Regular quadrature: q=%d (%d sampled pairs, %s)',o.q,size(plan.pairs,1),plan.status));end
    end
    if live||o.progress_interval>0,notify(sprintf('Stage %d/%d | %d patches | %d unknowns | assembling',stage,o.max_stages,numel(P),N));end
    assert(strcmp(o.operation,'solve'),'Unknown 3D MoM operation.');
    if isempty(fast)&&16*N^2*4>o.memory_limit_mb*2^20,error('MoM3D:Memory','Dense solve exceeds the configured RAM budget. Use MLFMM or reduce discretization.');end
    check_work(P,T,o,~isempty(fast));Q=cloud(P,T,o);b=rhs(Q,src,phys,sig);
    tt=tic;[C,An,profile]=corrections(P,T,Q,k,sig,o,~isempty(fast)&&~strcmp(o.preconditioner,'none'));near_s=toc(tt);
    fac=1i*sig*k*eta;
    if isempty(fast)
        A=fac*(dense(Q,k,sig,o)+C);[x,comp]=mom3d_linsolve(A,b,o);rr=norm(A*x-b)/max(norm(b),realmin);
        details=struct('solver','dense','dense_bytes',16*N^2);clear A
        if o.full_residual_target>0
            details.full_residual_target=o.full_residual_target;details.full_residual=rr;
            if rr>o.full_residual_target,error('MoM3D:FullResidual','Direct residual %.5g over all %d equations exceeds %.5g.',rr,N,o.full_residual_target);end
        end
    else
        if live||o.progress_interval>0,notify(sprintf('Near matrix ready (%.1f s); constructing multipole translations',near_s));end
        tt=tic;[apply,details]=fast(Q.xyz,k,sig,o);details.plan_seconds=toc(tt);Z=@(z)mom3d_current_product(Q.B,apply,C,z,k,fac);
        if live||o.progress_interval>0,notify(sprintf('Operator ready (%.1f s): %d far pairs, %d directional states; constructing preconditioner',details.plan_seconds,details.far_pairs,details.directional_states));end
        tt=tic;
        pre=[];details.preconditioner='none';split=o.inner_near_steps>0||o.left_overlap_lu;
        if split,assert(~isempty(An),'The flexible near solver needs a populated near preconditioner.');As=fac*An;Ls=@(v)v;
            if o.left_overlap_lu,[Ls,details.left_overlap]=mom3d_overlap_lu(As,T,P,o);end
            if strcmp(o.precision,'fp64_scaled')
                sd=sum(abs(Q.B{4}).^2,1)/k^2;for c0=1:3,sd=sd+sum(abs(Q.B{c0}).^2,1);end
                sc=1./sqrt(max(full(sd(:)),realmin));L0=Ls;Ls=@(v)sc.*L0(v);
            end
        end
        if ~isempty(An)
            pc_kind=o.preconditioner;if strcmp(pc_kind,'auto'),pc_kind='near_ilu';if N<=2500,pc_kind='near_lu';end;end
            if strcmp(pc_kind,'auto_budget')
                % Bound dense factor workspace even if the sparse near matrix fills in.
                if N<=2500&&96*double(N)^2<=.35*o.memory_limit_mb*2^20,pc_kind='near_lu';else,pc_kind='near_patch_spai';end
            end
            ras=ismember(pc_kind,{'near_schwarz','near_schwarz_strength','near_schwarz_pcoarse','near_schwarz_patch','near_support_lu','near_patch_spai'});
            if strcmp(pc_kind,'near_patch_spai')
                [pre,rd]=mom3d_patch_spai(fac*An,T,o);details.spai=rd;details.ilu_nnz=rd.factor_nnz;
            elseif strcmp(pc_kind,'near_support_lu')
                [pre,rd]=mom3d_support_lu(fac*An,T,P,o);details.support_lu=rd;details.ilu_nnz=rd.factor_nnz;
            elseif strcmp(pc_kind,'near_schwarz_patch')
                [pre,rd]=mom3d_patch_ras(fac*An,T,P,o);details.schwarz=rd;details.ilu_nnz=rd.factor_nnz;
            elseif strcmp(pc_kind,'near_schwarz_pcoarse')
                [pre,rd]=mom3d_p_coarse(fac*An,row_centers(Q,1:N),T,o);details.schwarz=rd;details.ilu_nnz=rd.factor_nnz;
                if rd.coarse_active,details.ilu_nnz=details.ilu_nnz+rd.coarse_factor_nnz;end
            elseif ras
                [pre,rd]=mom3d_ras(fac*An,row_centers(Q,1:N),o);details.schwarz=rd;details.ilu_nnz=rd.factor_nnz;
            elseif strcmp(pc_kind,'near_lu')
                [LL,UU,perm,cols]=lu(fac*An);pre=@(v)cols*(UU\(LL\(perm*v)));
            elseif strcmp(pc_kind,'near_ilu_amd')
                ix=symamd(An);ix=ix(:);back=ix;back(ix)=(1:N).';
                [LL,UU,perm]=ilu(fac*An(ix,ix),struct('type','ilutp','droptol',o.ilu_drop,'udiag',1));
                pre=@(v)ordered_pre(LL,UU,perm,ix,back,v);
            else
                [LL,UU,perm]=ilu(fac*An,struct('type','ilutp','droptol',o.ilu_drop,'udiag',1));pre=@(v)UU\(LL\(perm*v));
            end
            details.preconditioner=pc_kind;if ~ras,details.ilu_nnz=nnz(LL)+nnz(UU);end;clear An
        end
        details.preconditioner_seconds=toc(tt);
        if live||o.progress_interval>0,notify(sprintf('Preconditioner ready (%.1f s); starting GMRES',details.preconditioner_seconds));end
        audits=struct([]);
        while true
            tt=tic;
            if split
                opt=struct('restart',o.restart,'max_steps',o.max_iterations*o.restart,'tolerance',o.linear_tolerance, ...
                    'memory_limit_mb',o.memory_limit_mb,'inner_tol',o.inner_near_tolerance,'inner_steps',o.inner_near_steps, ...
                    'weight_inner',o.left_weight_inner,'checkpoints',[],'solve_options',o);
                if o.progress_interval>0,opt.checkpoints=o.progress_interval:o.progress_interval:opt.max_steps;end
                [x,trace]=mom3d_flexible_near(Z,b,As,pre,Ls,opt,Z,notify);iter=trace.steps;flag=~trace.passed;
                trace.true_unscaled=trace.checked;details.iterative_method='flexible_near_gmres';
            else,[x,flag,iter,trace]=mom3d_krylov(Z,b,Q,k,o,pre,notify);end
            details.iteration_seconds=toc(tt);details.iteration_history=trace;
            % GMRES explicitly applied this very operator to the returned current.
            reuse=~isempty(trace.true_unscaled)&&isfinite(trace.true_unscaled(end));
            if reuse,rr=trace.true_unscaled(end);else,rr=norm(Z(x)-b)/max(norm(b),realmin);end
            comp=[];details.krylov_residual_reused=reuse;details.gmres_flag=flag;details.iterations=iter;
            if split&&flag,error('MoM3D:Krylov','Flexible near GMRES did not reach %.4g in %d steps (%.4g).',o.linear_tolerance,iter,rr);end
            if rr>o.linear_tolerance*1.1,error('MoM3D:Krylov','True algebraic residual %.4g exceeds %.4g. Increase restart or preconditioner_radius; try near_lu within the RAM budget.',rr,o.linear_tolerance);end
            if o.full_residual_target==0,break;end
            tt=tic;v=verify_all_rows(Q,C,x,b,k,sig,eta,o);
            trial=struct('order',details.order,'far_pairs',details.far_pairs,'iterations',iter,'plan_seconds',details.plan_seconds, ...
                'iteration_seconds',details.iteration_seconds,'verification_seconds',toc(tt),'rows',v.rows,'algebraic',rr,'uncompressed',v.relative);
            wave=strcmp(details.solver,'diagonal_plane_wave_mlfma');
            if wave,trial.wave_orders=details.wave_orders;trial.extra_order=details.order;end
            audits=[audits;trial];clear v %#ok<AGROW>
            if live||o.progress_interval>0
                label=sprintf('Order %d',trial.order);
                if wave,label=sprintf('Multipole orders %s (padding %d)',mat2str(trial.wave_orders(:).'),trial.extra_order);end
                notify(sprintf('%s, all %d uncompressed equations: %.4g (target %.4g)',label,N,trial.uncompressed,o.full_residual_target));
            end
            if trial.uncompressed<=o.full_residual_target
                details.full_residual_target=o.full_residual_target;details.full_residual=trial.uncompressed;details.full_residual_attempts=audits;break;
            end
            if trial.order>=o.fmm_max_order||o.force_direct||trial.far_pairs==0
                if wave,error('MoM3D:FullResidual','Uncompressed residual %.5g over all %d equations exceeds %.5g with per-level orders %s. No qualified solution.',trial.uncompressed,N,o.full_residual_target,mat2str(trial.wave_orders(:).'));end
                error('MoM3D:FullResidual','Uncompressed residual %.5g over all %d equations exceeds %.5g at order %d (%d far pairs). No qualified solution. Check tree separation, linear tolerance and range of orders.',trial.uncompressed,N,o.full_residual_target,trial.order,trial.far_pairs);
            end
            % Near corrections, RHS, basis and preconditioner do not depend on the interpolation order.
            next=o;if wave,next.wave_extra_order=trial.order+1;else,next.fmm_order=trial.order+1;end
            pc=struct('preconditioner',details.preconditioner,'preconditioner_seconds',details.preconditioner_seconds);
            for name={'schwarz','support_lu','spai','ilu_nnz','left_overlap'},key=name{1};if isfield(details,key),pc.(key)=details.(key);end;end
            clear Z apply details
            tt=tic;[apply,details]=fast(Q.xyz,k,sig,next);details.plan_seconds=toc(tt);
            for name=fieldnames(pc).',key=name{1};details.(key)=pc.(key);end
            Z=@(z)mom3d_current_product(Q.B,apply,C,z,k,fac);
        end
        if o.residual_probes
            ids=unique(round(linspace(1,N,min(N,o.residual_probes))));details.reference_rows=ids;
            [rs,rxyz]=reference_rows(Q,C,x,b,ids,k,sig,eta,o);details.direct_sampled_residual=norm(rs)/max(norm(b(ids)),max(norm(b)*1e-8,realmin));
            details.reference_row_xyz_m=rxyz;details.reference_row_residual_over_rhs_peak=abs(rs)/max(max(abs(b)),realmin);
        end
    end
    details.near_assembly_seconds=near_s;details.near_profile=profile;orders=Q.orders;clear Q C An Z apply pre LL UU perm cols As Ls L0
    assert(all(isfinite(x))&&isfinite(rr),'Invalid linear solution.');
    s=struct('kind','mom3d_legendre_solution','patches',{P},'topology',T,'x',x,'precision_components',comp,'k',k,'eta',eta,'sig',sig,'options',o);
    if o.estimate_error||o.adaptive
        ind=indicator(P,T,x,src,phys,k,sig,eta,o,fast);s.error_map=ind;
    else,ind=[];s.error_map=[];end
    change=NaN;cp=[NaN NaN];
    if ~isempty(target)&&isfield(target,'direction_xyz')
        ff=observe(s,target,'farfield');s.farfield=ff;
        if ~isempty(previous)
            change=norm(ff.E_far_xyz(:)-previous(:))/max(norm(ff.E_far_xyz(:)),realmin);
            cp=polar_change(ff.E_far_xyz,previous,target,o.polarization_floor);
        end
        previous=ff.E_far_xyz;
    end
    history{end+1}=struct('patches',numel(P),'unknowns',N,'algebraic_residual',rr,'field_change',change,'co_cross_change',cp,'seconds',toc(clock),'operator',details, ...
        'quadrature',[max(max(orders.uv)) max(orders.near) max(orders.self)],'leaf_points',o.leaf_points);
    history{end}.patch_quadrature=orders;
    history{end}.far_quadrature=effective_far_order(s);
    if ~isempty(plan),history{end}.regular_quadrature=plan;end
    if live||o.progress_interval>0,notify(sprintf('Stage %d | verified residual %.3g | complex field change %.3g',stage,rr,change));end
    if ~o.adaptive,status='fixed_discretization';break;end
    opr=~isfield(details,'direct_sampled_residual')||details.direct_sampled_residual<=o.operator_tolerance;
    phase_ok=o.phase_target_rad==0||max(ind.phase_rate_rad_per_order)<=o.phase_target_rad;
    geom=max(ind.chart_error_lambda);if isfinite(change)&&max([cp change])<=o.field_tolerance&&norm(ind.value)<=o.indicator_tolerance&&geom<=o.geometry_tolerance_lambda&&rr<=o.linear_tolerance&&opr&&phase_ok,pass=pass+1;else,pass=0;end
    if pass>=2,status='converged_on_selected_observations';break;end
    status='stage_limit_not_converged';if stage==o.max_stages,break;end
    old=[o.q o.near_q o.self_q o.leaf_points o.fmm_order o.tree_depth o.far_q o.wave_leaf_lambda o.wave_extra_order];
    if o.quadrature_step>0,P=increment_local_rules(P,orders,o.quadrature_step,o.max_quadrature);end
    o.q=min(o.q+o.quadrature_step,max(o.q,o.max_quadrature));o.near_q=min(o.near_q+o.quadrature_step,max(o.near_q,o.max_quadrature));o.self_q=min(o.self_q+o.quadrature_step,max(o.self_q,o.max_quadrature));
    if o.far_quadrature_step>0,o.far_q=min(max(effective_far_order(s),o.far_q)+o.far_quadrature_step,max(o.max_quadrature,effective_far_order(s)));end
    if ~isempty(fast),o.leaf_points=max(1,ceil(o.leaf_points*o.leaf_shrink));o.fmm_order=min(o.fmm_max_order,o.fmm_order+o.multipole_step);o.tree_depth=min(32,o.tree_depth+o.depth_step);end
    if ~isempty(fast)&&strcmp(o.translation_method,'plane_wave'),o.wave_leaf_lambda=o.wave_leaf_lambda*o.leaf_shrink;o.wave_extra_order=min(o.fmm_max_order,o.wave_extra_order+o.multipole_step);end
    if ismember(o.refinement,{'quadrature','tree'})
        if isequal(old,[o.q o.near_q o.self_q o.leaf_points o.fmm_order o.tree_depth o.far_q o.wave_leaf_lambda o.wave_extra_order]),status='numerical_limit_not_converged';break;end
        continue;
    end
    marking=max((ind.value/o.indicator_tolerance).^2,(ind.chart_error_lambda/o.geometry_tolerance_lambda).^2);
    if o.phase_target_rad>0,marking=max(marking,(ind.phase_rate_rad_per_order/o.phase_target_rad).^2);end
    [a,ix]=sort(marking,'descend');j=find(cumsum(a)>=o.mark_fraction*sum(a),1);marked=ix(1:max(1,j));
    if ismember(o.refinement,{'p','hp'})
        smooth=~ind.open_rim(marked) & ind.crease_deg(marked)<o.crease_angle_deg & ind.chart_error_lambda(marked)<=o.geometry_tolerance_lambda ...
            & (isnan(ind.legendre_tail(marked))|ind.legendre_tail(marked)<o.tail_threshold);
        if o.phase_target_rad>0,smooth=smooth & ind.phase_rate_rad_per_order(marked)<=o.phase_target_rad;end
        can=marked(reshape(cellfun(@(z)any(patch_orders(z)<o.max_p),P(marked)),[],1) & (strcmp(o.refinement,'p') | smooth));
        for i=reshape(can,1,[]),P{i}=raise_order(P{i},o.max_p);end
        if isempty(can)&&strcmp(o.refinement,'p'),status='order_limit_not_converged';break;end
        marked=setdiff(marked,can);if strcmp(o.refinement,'p'),marked=[];end
    end
    if ~isempty(marked),P=mom3d_geometry('refine',P,marked);end
end
s.history=history;s.status=status;out=s;info.status=status;
end
function out=verify_all_rows(Q,C,X,b,k,sig,eta,o)
% One direct Green tile for every trial vector. Keep scalar/vector potentials separate.
n=size(Q.xyz,1);cols=size(X,2);assert((128*n+48*numel(b))*cols<.30*o.memory_limit_mb*2^20,'Decrease the number of simultaneous verification currents.');
v=complex(zeros(n,4*cols));for d=1:4,v(:,d:4:end)=Q.B{d}*X;end
grouped=~strcmp(o.backend,'mcode_serial')&&~strcmp(o.audit_product,'tiles')&&exist('mlfmm3d_direct_audit','file')==2&&exist('mlfmm3d_group_mex','file')==3&&n<intmax('int32')/4;
if strcmp(o.backend,'cuda'),grouped=grouped&&(160*n+64)<.8*o.gpu_limit_mb*2^20;end
if strcmp(o.audit_product,'grouped')&&~grouped,error('MoM3D:AuditBackend','Grouped exact audit unavailable on this backend or memory budget.');end
if grouped
    try
        f=mlfmm3d_direct_audit(Q.xyz,v,k,sig,o);
    catch ex
        oom=strcmp(ex.identifier,'MoM3D:FMMGPU')&&~isempty(regexp(ex.message,'returned 2\.','once'));
        if ~oom||~strcmp(o.audit_product,'auto'),rethrow(ex);end
        grouped=false; % Actual available VRAM can be less than the user's budget.
    end
end
if grouped,method='grouped_all_pairs';else,method='tiled_direct';f=point_direct(Q.xyz,v,k,sig,o);end
y=C*X-Q.B{4}.'*f(:,4:4:end)/k^2;
for d=1:3,y=y+Q.B{d}.'*f(:,d:4:end);end
r=b-1i*sig*k*eta*y;
out=struct('residual',r,'rhs',b,'relative',sqrt(sum(abs(r).^2,1))/max(norm(b),realmin),'rows',numel(b),'compressed',false);
out.product=method;
out.row_xyz_m=row_centers(Q,1:numel(b));
end
function reset_blas(n),previous=mom3d_green_mex('blas_threads',n);end
function o=options(v)
o=struct('operation','solve','backend','mcode_serial','precision','fp64_compat','precision_bits',192,'native_threads',0, ...
 'time_convention','exp(+iwt)','basis_order',1,'geometry_order',2,'radial_segments',2,'azimuth_sectors',8, ...
 'q',3,'near_q',4,'self_q',5,'edge_quadrature','tensor','near_assembly','auto','near_ratio',1,'block_points',256,'memory_limit_mb',2048,'gpu_limit_mb',512,'gpu_min_tile_pairs',2048, ...
 'estimate_error',true,'adaptive',false,'refinement','hp','max_p',5,'max_stages',4,'mark_fraction',.5,'tail_threshold',.32,'crease_angle_deg',25, ...
 'indicator_tolerance',.02,'geometry_tolerance_lambda',.01,'field_tolerance',.002,'linear_tolerance',1e-8,'restart',100,'max_iterations',50, ...
 'leaf_points',96,'tree_depth',12,'fmm_order',4,'fmm_max_order',6,'separation',1.8,'directional',true,'force_direct',false,'operator_probes',12,'operator_tolerance',1e-4,'residual_probes',8,'polarization_floor',1e-7,'preconditioner','auto','ilu_drop',.002, ...
 'schwarz_core_dofs',256,'schwarz_halo_dofs',128,'schwarz_halo_energy',.9,'schwarz_sweeps',1,'surface_hierarchy',false, ...
 'translation_method','interpolation','wave_leaf_lambda',.8,'wave_interp',10,'wave_extra_order',0,'wave_device',true, ...
 'inner_near_steps',0,'inner_near_tolerance',.1,'left_overlap_lu',false,'left_weight_inner',false, ...
 'support_neighbor_layers',1,'support_work_ratio',0,'audit_product','auto','full_residual_target',0,'regular_quadrature_target',0,'regular_quadrature_probes',48, ...
 'quadrature_step',0,'max_quadrature',16,'far_q',0,'far_quadrature_step',0,'phase_target_rad',0,'leaf_shrink',1,'multipole_step',0,'depth_step',0,'interaction_cache_mb',256,'progress_interval',0,'min_transfer_saving',1,'preconditioner_radius',2,'retain_tree',false);
for f=fieldnames(v).',assert(isfield(o,f{1}),['Unknown option: ' f{1}]);o.(f{1})=v.(f{1});end
assert(all([o.far_q,o.far_quadrature_step]>=0)&&all([o.far_q,o.far_quadrature_step]==fix([o.far_q,o.far_quadrature_step])),'Expected nonnegative far-field quadrature settings.');
assert(isscalar(o.phase_target_rad)&&isfinite(o.phase_target_rad)&&o.phase_target_rad>=0,'Invalid local phase-rate target.');
assert(ismember(o.backend,{'mcode_serial','native_cpu','cuda'})&&ismember(o.precision,{'fp64_compat','fp64_scaled','double_double','quad_double','mpfr'}));
assert(ismember(o.time_convention,{'exp(+iwt)','exp(-iwt)'})&&ismember(o.refinement,{'h','p','hp','quadrature','tree'}));
for f={'basis_order','geometry_order','radial_segments','azimuth_sectors','q','near_q','self_q','block_points','max_p','max_stages','restart','max_iterations','leaf_points','tree_depth','fmm_order','precision_bits'}
    z=o.(f{1});assert(isscalar(z)&&isfinite(z)&&z>=1&&z==fix(z),['Invalid ' f{1}]);end
assert(o.q>=o.basis_order+1&&o.near_q>=o.q&&o.self_q>=o.q&&o.geometry_order<=5&&o.max_p<=12);
assert(ismember(o.edge_quadrature,{'tensor','duffy'}),'Unknown common-edge quadrature.');
assert(ismember(o.near_assembly,{'auto','reference','cached','batched'}),'Unknown near assembly method.');
if strcmp(o.near_assembly,'batched')&&(strcmp(o.backend,'mcode_serial')||~ismember(o.precision,{'fp64_compat','fp64_scaled'}))
    error('MoM3D:SingularBackend','Batched singular assembly requires a native FP64 backend.');end
assert(o.memory_limit_mb>0&&o.gpu_limit_mb>0&&o.near_ratio>=0&&o.mark_fraction>0&&o.mark_fraction<=1&&o.linear_tolerance>0&&o.field_tolerance>0&&o.indicator_tolerance>0);
assert(o.fmm_order>=2&&o.fmm_order<=o.fmm_max_order&&o.fmm_max_order<=10&&o.fmm_max_order==fix(o.fmm_max_order)&&o.operator_tolerance>0&&o.separation>1&&o.operator_probes==fix(o.operator_probes)&&o.operator_probes>=0);
assert(o.native_threads==fix(o.native_threads)&&o.native_threads>=0&&o.precision_bits>=53);
assert(o.geometry_tolerance_lambda>0);
assert(isscalar(o.min_transfer_saving)&&isfinite(o.min_transfer_saving)&&o.min_transfer_saving>=0);
assert(isscalar(o.interaction_cache_mb)&&isfinite(o.interaction_cache_mb)&&o.interaction_cache_mb>=0);
assert(o.tail_threshold>0&&o.tail_threshold<=1&&o.crease_angle_deg>0&&o.crease_angle_deg<=90);
for f={'gpu_min_tile_pairs','quadrature_step','multipole_step','depth_step','progress_interval'},v=o.(f{1});assert(isscalar(v)&&isfinite(v)&&v>=0&&v==fix(v));end
assert(o.max_quadrature>=1&&o.max_quadrature==fix(o.max_quadrature)&&o.leaf_shrink>0&&o.leaf_shrink<=1);
if o.adaptive&&strcmp(o.refinement,'quadrature'),assert(o.quadrature_step>0,'Choose a positive quadrature step.');end
if o.adaptive&&strcmp(o.refinement,'tree'),assert(o.leaf_shrink<1||o.multipole_step>0||o.depth_step>0,'Choose a tree refinement parameter.');end
assert(ismember(o.preconditioner,{'auto','auto_budget','none','near_ilu','near_ilu_amd','near_lu','near_schwarz','near_schwarz_strength','near_schwarz_pcoarse','near_schwarz_patch','near_support_lu','near_patch_spai'})&&isfinite(o.preconditioner_radius)&&o.preconditioner_radius>=0&&o.ilu_drop>0&&o.ilu_drop<1&&o.residual_probes>=0&&o.residual_probes==fix(o.residual_probes)&&o.polarization_floor>0&&o.polarization_floor<=1);
assert(isscalar(o.support_neighbor_layers)&&ismember(o.support_neighbor_layers,[0 1])&&isscalar(o.support_work_ratio)&&isfinite(o.support_work_ratio)&&o.support_work_ratio>=0);
assert(ismember(o.audit_product,{'auto','tiles','grouped'}),'Unknown uncompressed audit product.');
assert(ismember(o.translation_method,{'interpolation','plane_wave'})&&isscalar(o.wave_leaf_lambda)&&isfinite(o.wave_leaf_lambda)&&o.wave_leaf_lambda>0);
assert(isscalar(o.wave_interp)&&ismember(o.wave_interp,4:32)&&isscalar(o.wave_extra_order)&&ismember(o.wave_extra_order,0:64));
assert(isscalar(o.inner_near_steps)&&ismember(o.inner_near_steps,0:128)&&isscalar(o.inner_near_tolerance)&&o.inner_near_tolerance>0&&o.inner_near_tolerance<1);
for f={'left_weight_inner','left_overlap_lu','wave_device'},v=o.(f{1});assert(isscalar(v)&&ismember(v,[0 1]));end
assert(~o.left_weight_inner||(o.left_overlap_lu&&o.inner_near_steps>0),'A weighted inner solve requires left LU and positive inner steps.');
assert(isscalar(o.schwarz_halo_energy)&&isfinite(o.schwarz_halo_energy)&&o.schwarz_halo_energy>0&&o.schwarz_halo_energy<=1);
assert(isscalar(o.schwarz_sweeps)&&ismember(o.schwarz_sweeps,1:3)&&isscalar(o.surface_hierarchy)&&ismember(o.surface_hierarchy,[0 1]));
assert(isscalar(o.schwarz_core_dofs)&&isfinite(o.schwarz_core_dofs)&&o.schwarz_core_dofs>=1&&o.schwarz_core_dofs==fix(o.schwarz_core_dofs));
assert(isscalar(o.schwarz_halo_dofs)&&isfinite(o.schwarz_halo_dofs)&&o.schwarz_halo_dofs>=0&&o.schwarz_halo_dofs==fix(o.schwarz_halo_dofs));
assert(isscalar(o.full_residual_target)&&isreal(o.full_residual_target)&&isfinite(o.full_residual_target)&&o.full_residual_target>=0, ...
    'full_residual_target must be zero (off) or a positive finite tolerance.');
assert(isscalar(o.regular_quadrature_target)&&isreal(o.regular_quadrature_target)&&isfinite(o.regular_quadrature_target)&&o.regular_quadrature_target>=0);
assert(isscalar(o.regular_quadrature_probes)&&ismember(o.regular_quadrature_probes,1:512),'Choose 1 to 512 regular block probes.');
end
function q=polar_change(E,A,target,floor0)
u=target.direction_xyz;u=u./sqrt(sum(u.^2,2));
if isfield(target,'polarization_frame')
    R=target.polarization_frame;assert(isequal(size(R),[3 3])&&isreal(R)&&norm(R.'*R-eye(3),'fro')<1e-10&&det(R)>0,'Expected proper polarization frame.');
    E=E*R;A=A*R;u=u*R;
end
p=atan2(u(:,2),u(:,1));ct=u(:,3);st=hypot(u(:,1),u(:,2));ep=[-sin(p) cos(p) zeros(size(p))];et=[ct.*cos(p) ct.*sin(p) -st];
axis={et.*cos(p)-ep.*sin(p),et.*sin(p)+ep.*cos(p)};q=zeros(1,2);
for j=1:2,q(j)=norm(sum((E-A).*axis{j},2))/max([norm(sum(E.*axis{j},2)) floor0*norm(E,'fro') realmin]);end
end
function [r,xyz]=reference_rows(Q,C,x,b,ids,k,sig,eta,o)
hit=false(size(Q.xyz,1),1);v=zeros(size(Q.xyz,1),4);for d=1:4,hit=hit|any(Q.B{d}(:,ids),2);v(:,d)=Q.B{d}*x;end
rr=find(hit);f=zeros(numel(rr),4);for a=1:o.block_points:numel(rr)
    ii=a:min(numel(rr),a+o.block_points-1);for j=1:o.block_points:size(v,1),jj=j:min(size(v,1),j+o.block_points-1);
        f(ii,:)=f(ii,:)+mom3d_green(Q.xyz(rr(ii),:),Q.xyz(jj,:),k,sig,o)*v(jj,:);
    end
end
y=C(ids,:)*x-Q.B{4}(rr,ids).'*f(:,4)/k^2;for d=1:3,y=y+Q.B{d}(rr,ids).'*f(:,d);end
r=b(ids)-1i*sig*k*eta*y;
xyz=row_centers(Q,ids);
end
function xyz=row_centers(Q,ids)
w=abs(Q.B{1}(:,ids))+abs(Q.B{2}(:,ids))+abs(Q.B{3}(:,ids));xyz=full(w.'*Q.xyz)./max(full(sum(w,1)).',realmin);
end
function check_work(P,T,o,fast)
p=max(cellfun(@(a)a.p,P));orders=integration_orders(P,o);ss=max(orders.self);
estimate=8*(sum(prod(orders.uv,2))*2*p*(p+1)*20+ss^4*2*p*(p+1)*12)+48*o.block_points^2;
if ~fast
    bytes=64;if strcmp(o.precision,'double_double'),bytes=112;elseif strcmp(o.precision,'quad_double'),bytes=192;elseif strcmp(o.precision,'mpfr'),bytes=160+2*ceil(o.precision_bits/8);end
    estimate=estimate+bytes*T.n^2;
end
assert(estimate<o.memory_limit_mb*2^20,'Requested mesh/degree/quadrature exceeds RAM budget before assembly.');
end
function T=topology(P)
A=mom3d_geometry('edges',P);ne=max(A.id(:));nf=numel(P);po=cellfun(@(x)x.p,P).';assert(all(po==fix(po)&po>=1&po<=13));
uv=zeros(nf,2);for e=1:nf,uv(e,:)=patch_orders(P{e});end
% The trace degree follows the tangent coordinate of each shared edge.
ep=uv(:,[1 2 1 2]);pm=accumarray(A.id(:),ep(:),[ne 1],@min);pm(A.count==1)=0;start=[0;cumsum(pm)];
% Reserve interior IDs in original patch order, even when building by degree.
interiors=(uv(:,1)-1).*uv(:,2)+(uv(:,2)-1).*uv(:,1);
offset=start(end)+[0;cumsum(interiors)];T.loc=cell(1,nf);
[orders,~,types]=unique(uv,'rows');sides=[4 2;1 3];
for h=1:size(orders,1)
    spec=cell(1,2);
    for ax=1:2
        [j,l]=ndgrid(0:orders(h,3-ax)-1,0:orders(h,ax));
        spec{ax}=[repmat(ax,numel(l),1) l(:) j(:)];
    end
    spec=vertcat(spec{:});tr=find(spec(:,2)<2);inside=find(spec(:,2)>=2);
    l=spec(tr,2).';j=spec(tr,3).';side=reshape(sides(sub2ind([2 2],spec(tr,1),l.'+1)),1,[]);
    ids=find(types==h);chunk=max(1,floor(65536/size(spec,1)));
    for k=1:chunk:numel(ids)
        patch=ids(k:min(k+chunk-1,end));edge=A.id(patch,side);sz=size(edge);
        id=zeros(numel(patch),size(spec,1));sg=ones(size(id));
        id(:,tr)=(reshape(start(edge(:)),sz)+j+1).*(j<reshape(pm(edge(:)),sz));
        first=reshape(A.first(edge(:)),sz)==patch+(side-1)*nf;
        sg(:,tr)=(2*l-1).*(2*first-1).*(1-2*(A.reverse(patch,side)&mod(j,2)));
        if ~isempty(inside),id(:,inside)=offset(patch)+(1:numel(inside));end
        for i=1:numel(patch)
            e=patch(i);keep=id(i,:)~=0;
            if any(keep),desc=spec(keep,:);ii=id(i,keep);ss=sg(i,keep);
            else,desc=[];ii=[];ss=[];end
            T.loc{e}=struct('spec',desc,'id',ii,'sign',ss,'p',po(e),'p_uv',uv(e,:));
        end
    end
end
T.n=offset(end);T.edges=A;T.edge_order=pm;
end
function v=patch_orders(a)
if isfield(a,'p_uv'),v=a.p_uv;else,v=[a.p a.p];end
end
function a=raise_order(a,limit)
if isfield(a,'p_uv')
    a.p_uv=a.p_uv+(a.p_uv<limit);a.p=max(a.p_uv);
else,a.p=a.p+(a.p<limit);end
end
function [t,w]=gauss(n)
persistent ns xs ws
if isempty(ns),ns=[];xs={};ws={};end
j=find(ns==n,1);if isempty(j)
 v=(1:n-1)./sqrt(4*(1:n-1).^2-1);[V,D]=eig(diag(v,1)+diag(v,-1));[t,ix]=sort(diag(D));w=2*V(1,ix).'.^2;
 ns(end+1)=n;xs{end+1}=t;ws{end+1}=w;
else,t=xs{j};w=ws{j};end
end
function [u,v,w]=rule(n)
[t,a]=gauss(n(1));if numel(n)==1||n(1)==n(end),s=t;b=a;else,[s,b]=gauss(n(2));end
[U,V]=ndgrid(t,s);u=U(:);v=V(:);w=reshape(a*b.',[],1);
end
function [P,L,D]=shapes(t,n)
P=ones(numel(t),n+1);P(:,2)=t;
for j=2:n,P(:,j+1)=((2*j-1)*t.*P(:,j)-(j-1)*P(:,j-1))/j;end
L=P;D=P;L(:,1)=(1-t)/2;L(:,2)=(1+t)/2;D(:,1)=-.5;D(:,2)=.5;
for j=2:n,L(:,j+1)=P(:,j+1)-P(:,j-1);D(:,j+1)=(2*j-1)*P(:,j);end
end
function z=local(p,b,u,v,w)
g=mom3d_geometry('eval',p,u,v);z.x=g{1};ru=g{2};rv=g{3};z.jac=sqrt(sum(cross(ru,rv,2).^2,2));
assert(all(z.jac>0)&&all(isfinite(z.jac)),'Degenerate geometry map.');
% Share only the reference-square polynomials at identical quadrature nodes.
persistent lastp lastu lastv vals
small=isa(u,'double')&&isa(v,'double')&&numel(u)*(b.p+1)<=8192;
if small&&isequal(b.p,lastp)&&isequal(u,lastu)&&isequal(v,lastv)
    Pu=vals{1};Lu=vals{2};Du=vals{3};Pv=vals{4};Lv=vals{5};Dv=vals{6};
else
    [Pu,Lu,Du]=shapes(u,b.p);[Pv,Lv,Dv]=shapes(v,b.p);
    if small,lastp=b.p;lastu=u;lastv=v;vals={Pu,Lu,Du,Pv,Lv,Dv};end
end
sz=[numel(u),numel(b.id)];U=zeros(sz);V=U;div=U;
for ax=1:2
    if isempty(b.spec),continue;end
    j=find(b.spec(:,1)==ax);a=b.spec(j,2)+1;c=b.spec(j,3)+1;
    if ax==1,U(:,j)=Lu(:,a).*Pv(:,c);div(:,j)=Du(:,a).*Pv(:,c);
    else,V(:,j)=Lv(:,a).*Pu(:,c);div(:,j)=Dv(:,a).*Pu(:,c);end
end
z.B=cell(1,4);for d=1:3,z.B{d}=(ru(:,d).*U+rv(:,d).*V).*w.*b.sign;end
z.B{4}=div.*w.*b.sign;z.id=b.id;
end
function r=integration_orders(P,o)
nf=numel(P);base=max(o.q,1+max(cellfun(@(p)p.p,P)));
r.uv=repmat(base,nf,2);r.near=repmat(o.near_q,nf,1);r.self=repmat(o.self_q,nf,1);
r.duffy=repmat(strcmp(o.edge_quadrature,'duffy'),nf,1);
for e=find(cellfun(@(p)isfield(p,'quadrature'),P(:))).'
    v=P{e}.quadrature;
    assert(isstruct(v)&&isscalar(v)&&all(ismember(fieldnames(v),{'regular_uv','near_q','self_q','edge_quadrature'})),'Invalid patch quadrature fields.');
    for key={'regular_uv','near_q','self_q'}
        f=key{1};if ~isfield(v,f),continue;end;x=v.(f);count=1+strcmp(f,'regular_uv');
        assert(isnumeric(x)&&isreal(x)&&isvector(x)&&numel(x)==count&&all(isfinite(x(:))&x(:)>=1&x(:)==fix(x(:))),'Invalid patch quadrature order.');
        if count==2,r.uv(e,:)=max(base,double(x(:).'));
        elseif strcmp(f,'near_q'),r.near(e)=max(r.near(e),x);else,r.self(e)=max(r.self(e),x);end
    end
    if isfield(v,'edge_quadrature')
        assert(ismember(v.edge_quadrature,{'tensor','duffy'}),'Invalid patch edge quadrature.');
        r.duffy(e)=r.duffy(e)||strcmp(v.edge_quadrature,'duffy');
    end
end
r.near=max(r.near,max(r.uv,[],2));r.self=max(r.self,r.near);
end
function P=increment_local_rules(P,r,step,limit)
advance=@(x)min(x+step,max(x,limit));
for e=find(cellfun(@(p)isfield(p,'quadrature'),P(:))).'
    P{e}.quadrature.regular_uv=advance(r.uv(e,:));
    P{e}.quadrature.near_q=advance(r.near(e));P{e}.quadrature.self_q=advance(r.self(e));
end
end
function Q=cloud(P,T,o)
Q.orders=integration_orders(P,o);nf=numel(P);[uv,~,group]=unique(Q.orders.uv,'rows');
rules=cell(size(uv,1),3);for j=1:size(uv,1),[rules{j,:}]=rule(uv(j,:));end
off=[0;cumsum(prod(Q.orders.uv,2))];Q.xyz=zeros(off(end),3);Q.rows=cell(1,nf);Q.loc=cell(1,nf);ii=cell(1,nf);jj=ii;val=cell(nf,4);
for e=1:nf
    z=local(P{e},T.loc{e},rules{group(e),:});idx=off(e)+1:off(e+1);Q.xyz(idx,:)=z.x;Q.rows{e}=idx;Q.loc{e}=z;
    ids=reshape(z.id,1,[]);a=idx(ones(numel(ids),1),:).';b=ids(ones(numel(idx),1),:);
    ii{e}=a(:);jj{e}=b(:);for d=1:4,val{e,d}=z.B{d}(:);end
end
I=vertcat(ii{:});J=vertcat(jj{:});for d=1:4,Q.B{d}=sparse(I,J,vertcat(val{:,d}),off(end),T.n);end
end
function b=rhs(Q,src,phys,sig)
inc=src.illumination;x=Q.xyz;
switch inc.kind
 case 'plane_wave'
    u=reshape(inc.direction,1,3);a=reshape(inc.E0,1,3);
    assert(abs(norm(u)-1)<1e-10&&abs(u*a.')<1e-10*norm(a)&&norm(a)>0,'Expected transverse plane wave.');
    E=exp(-sig*1i*2*pi*phys.f/299792458*(x*u.'))*a;
 case 'gaussian'
    if isempty(which('gaussian_source')),addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))),'gaussian_source'));end
    c=inc.options;c.evaluation='near';v=gaussian_source(inc.source,struct('xyz_m',x),phys,c);E=v.E_Vpm;
    if sig<0,E=conj(E);end
 case 'callback',E=inc.evaluate_e(x);
 otherwise,error('MoM3D:Source','Unsupported illumination.');
end
assert(isequal(size(E),size(x))&&all(isfinite(E(:))));b=0;for d=1:3,b=b+Q.B{d}.'*E(:,d);end
end
function M=block(a,b,G,k)
M=-(a.B{4}.'*(G*b.B{4}))/k^2;
for d=1:3,M=M+a.B{d}.'*(G*b.B{d});end
end
function M=selfblock(p,b,q,k,sig,o)
% Split the inner parameter square into four triangles about each test point.
[u,v,w]=rule(q);t=local(p,b,u,v,w);M=zeros(numel(b.id));[s,a,wi]=rule(q);s=(1+s)/2;a=(1+a)/2;wi=wi/4;
corn=[-1 -1;1 -1;1 1;-1 1;-1 -1];nn=numel(s);
for side=1:4
    A=corn(side,:);B=corn(side+1,:);x=(1-a)*A+a*B;
    U=u.'+s.*(x(:,1)-u.');V=v.'+s.*(x(:,2)-v.');
    detj=abs((A(1)-u).*(B(2)-v)-(A(2)-v).*(B(1)-u));
    weights=(wi.*s)*detj.';z=local(p,b,U(:),V(:),weights(:));
    delta=z.x-kron(t.x,ones(nn,1));r=sqrt(sum(delta.^2,2));G=exp(-sig*1i*k*r)./(4*pi*r);
    for d=1:4
        f=1;if d==4,f=-1/k^2;end
        v1=reshape(sum(reshape(G.*z.B{d},nn,numel(u),[]),1),numel(u),numel(b.id));M=M+f*t.B{d}.'*v1;
    end
end
M=(M+M.')/2;
end
function [u,v]=from_edge(side,t,s)
% t runs in the local edge numbering convention, s from edge to interior.
t=2*t-1;s=2*s-1;
switch side
case 1,u=t;v=s;
case 2,u=-s;v=t;
case 3,u=t;v=-s;
case 4,u=s;v=t;
end
end
function M=edgeblock(P,T,i,j,e1,e2,n,k,sig)
% t1 and t2 have the same physical orientation; d is their difference.
% Partition the (d,s1,s2) cube by its largest coordinate, removing 1/R.
[g,w]=gauss(n);g=(g+1)/2;w=w/2;
[a,b,c]=ndgrid(g,g,g);a=a(:);b=b(:);c=c(:);
[wa,wb,wc]=ndgrid(w,w,w);ww=wa(:).*wb(:).*wc(:);
flip=T.edges.reverse(i,e1)~=T.edges.reverse(j,e2);
M=zeros(numel(T.loc{i}.id),numel(T.loc{j}.id));
for l=1:n
    r=g(l);
    for zone=1:3
        if zone==1,d=r*ones(size(a));s1=r*b;s2=r*c;
        elseif zone==2,d=r*b;s1=r*ones(size(a));s2=r*c;
        else,d=r*b;s1=r*c;s2=r*ones(size(a));end
        lo=(1-d).*a;hi=lo+d;wt=16*w(l)*ww.*(1-d)*r^2;
        for half=1:2
            if half==1,t1=lo;t2=hi;else,t1=hi;t2=lo;end
            if flip,t2=1-t2;end
            [u,v]=from_edge(e1,t1,s1);z1=local(P{i},T.loc{i},u,v,1);
            [u,v]=from_edge(e2,t2,s2);z2=local(P{j},T.loc{j},u,v,1);
            dist=sqrt(sum((z1.x-z2.x).^2,2));G=wt.*exp(-sig*1i*k*dist)./(4*pi*dist);
            for h=1:4
                f=1;if h==4,f=-1/k^2;end
                M=M+f*z1.B{h}.'*(G.*z2.B{h});
            end
        end
    end
end
end
function blocks=singular_reference(P,T,jobs,k,sig,o)
% Read-only block oracle used to qualify compiled implementations.
blocks=cell(size(jobs,1),1);
for i=1:numel(blocks)
    j=jobs(i,:);if j(1)==j(2),blocks{i}=selfblock(P{j(1)},T.loc{j(1)},j(5),k,sig,o);
    else,blocks{i}=edgeblock(P,T,j(1),j(2),j(3),j(4),j(5),k,sig);end
end
end
function [C,An,profile]=corrections(P,T,Q,k,sig,o,pc)
if nargin<7,pc=false;end
allclock=tic;
nf=numel(P);cen=zeros(nf,3);rad=zeros(nf,1);vc=T.edges.vertex;
for e=1:nf,c=P{e}.ctrl;cen(e,:)=mean(c);rad(e)=max(sqrt(sum((c-cen(e,:)).^2,2)));end
% Include equality independent of the last bits of patch centres/radii.
near_eps=64*eps(max([norm(max(cen)-min(cen))+2*max(rad);abs(cen(:))]));
C=sparse(T.n,T.n);An=[];if pc,An=sparse(T.n,T.n);end
qn=Q.orders.near;same_rule=all(Q.orders.uv==qn,2);near=Q.loc;
for n0=unique(qn(~same_rule)).'
    [u,v,w]=rule(n0);
    for a=find(qn==n0&~same_rule).',near{a}=local(P{a},T.loc{a},u,v,w);end
end
% Large sparse indexed updates repeatedly move the entire CSC structure.
% Sum the same unordered patch pairs in bounded triplet blocks instead.
batched=nf>=128;cap=max(15000,min(1500000,floor(o.memory_limit_mb*2^20*.02/64)));
buf=cell(0,4);nc=0;nt=0;levelsC={};levelsA={};
if batched,buf=cell(1024,4);end
native=~strcmp(o.backend,'mcode_serial')&&ismember(o.precision,{'fp64_compat','fp64_scaled'})&& ...
    ismember(o.near_assembly,{'auto','batched'})&&exist('mom3d_singular_batch','file')==2&&exist('mom3d_singular_mex','file')==3;
if native&&strcmp(o.backend,'cuda'),native=ispc&&exist(fullfile(fileparts(mfilename('fullpath')),'mom3d_singular_cuda.dll'),'file')==2;end
if strcmp(o.near_assembly,'batched')&&~native,error('MoM3D:SingularBackend','Build the singular native backend first.');end
tt=tic;s=mom3d_near_plan(P,T,Q.orders,k,o,native);profile=s.stats;profile.plan_seconds=toc(tt);
tt=tic;blocks=cell(size(s.jobs,1),1);
handled=false;
if native&&~isempty(blocks)
    [blocks,handled]=mom3d_singular_batch(P,T,s.jobs,k,sig,o);
    if handled,profile.execution=o.backend;
    elseif strcmp(o.near_assembly,'batched'),error('MoM3D:SingularBackend','This batch is outside the native limits.');
    else
        s=mom3d_near_plan(P,T,Q.orders,k,o,false);s.stats.plan_seconds=profile.plan_seconds;
        profile=s.stats;blocks=cell(size(s.jobs,1),1);
    end
end
if ~handled&&~isempty(blocks)
    blocks=singular_reference(P,T,s.jobs,k,sig,o);
    profile.execution='cached_mcode';
end
profile.prepared_seconds=toc(tt);
% Batch only the small host tiles. Never divert a CUDA tile or alter a
% self/edge rule. Bound both the test-row outputs and per-worker scratch.
host=pc&&batched&&exist('OCTAVE_VERSION','builtin')~=0&&exist('mom3d_host_oct','file')==3&& ...
    ismember(o.backend,{'native_cpu','cuda'})&&o.native_threads~=1&&ismember(o.precision,{'fp64_compat','fp64_scaled'});
profile.parallel_regular_blocks=0;
if host
    nq=max([prod(double(Q.orders.uv),2);double(qn(:)).^2]);nb=max(cellfun(@(v)numel(v.id),T.loc));
    host=nq<=512&&nb<=512&&(~strcmp(o.backend,'cuda')||nq^2<o.gpu_min_tile_pairs);
    workers=o.native_threads;if ~workers,workers=32;end
    scratch=8*workers*(2*nq^2+nq*nb+nb^2);
    maxpairs=floor((.025*o.memory_limit_mb*2^20-scratch)/(32*max(1,nb^2)+1024));
end
for a=1:nf
    shared=any(vc==vc(a,1)|vc==vc(a,2)|vc==vc(a,3)|vc==vc(a,4),2);
    dist=sqrt(sum((cen-cen(a,:)).^2,2));sumrad=rad+rad(a);
    improved=shared|(dist<=o.near_ratio*sumrad+near_eps);usepc=pc&(shared|dist<=max(o.preconditioner_radius,o.near_ratio)*sumrad+near_eps);
    ix=find((improved|usepc) & (1:nf).'>=a);
    grouped=host&&numel(ix)>=4&&numel(ix)<=maxpairs;
    if grouped
        bases=mom3d_host_oct('blocks',Q.loc{a},Q.loc(ix),k,sig,workers);
        high=improved(ix)&~shared(ix)&~(same_rule(a)&same_rule(ix));
        refined=cell(size(ix));
        if any(high),refined(high)=mom3d_host_oct('blocks',near{a},near(ix(high)),k,sig,workers);end
        profile.parallel_regular_blocks=profile.parallel_regular_blocks+numel(ix)+nnz(high);
    end
    for pair=1:numel(ix)
        b=ix(pair);
        l=Q.loc{a};r=Q.loc{b};e1=[];e2=[];correct=improved(b);
        if correct&&a~=b
            if (Q.orders.duffy(a)||Q.orders.duffy(b))&&shared(b),[e1,e2]=find(T.edges.id(a,:).'==T.edges.id(b,:));end
            correct=~(same_rule(a)&&same_rule(b))||numel(e1)==1;
        end
        % Equal tensor blocks cancel exactly; only the preconditioner needs their value.
        if grouped,base=bases{pair};
        elseif correct||pc,base=block(l,r,mom3d_green(l.x,r.x,k,sig,o),k);end
        if correct
            if a==b
                z=s.self(a);if z,new=blocks{z};else,new=selfblock(P{a},T.loc{a},Q.orders.self(a),k,sig,o);end
            elseif numel(e1)==1
                z=s.edge(T.edges.id(a,e1));if z,new=blocks{z};else,new=edgeblock(P,T,a,b,e1,e2,max(qn(a),qn(b)),k,sig);end
            elseif grouped&&high(pair),new=refined{pair};
            else,v1=near{a};v2=near{b};new=block(v1,v2,mom3d_green(v1.x,v2.x,k,sig,o),k);end
            H=new-base;
            if ~batched,C(l.id,r.id)=C(l.id,r.id)+H;if a~=b,C(r.id,l.id)=C(r.id,l.id)+H.';end;end
        elseif pc,new=base;end
        if batched
            % Keep zero triplets and batch boundaries in their original summation order.
            left_ids=reshape(l.id,1,[]);right_ids=reshape(r.id,1,[]);
            ir=left_ids(ones(numel(right_ids),1),:).';jc=right_ids(ones(numel(left_ids),1),:);
            nc=nc+1;nt=nt+numel(ir);
            if nc>size(buf,1),buf(2*size(buf,1),4)={[]};end
            buf{nc,1}=ir(:);buf{nc,2}=jc(:);w0=1/(1+(a==b));
            if correct,buf{nc,3}=w0*H(:);else,buf{nc,3}=zeros(numel(ir),1);end
            if pc,buf{nc,4}=w0*new(:);end
            if nt>=cap,flush();end
        elseif pc,An(l.id,r.id)=An(l.id,r.id)+new;if a~=b,An(r.id,l.id)=An(r.id,l.id)+new.';end,end
    end
    if grouped,bases=[];refined=[];end
    if o.progress_interval>0&&nf>=1000&&mod(a,ceil(nf/10))==0,fprintf('Near blocks: %d / %d patches\n',a,nf);end
end
if batched
    flush();for j=1:numel(levelsC),if ~isempty(levelsC{j}),C=C+levelsC{j};end;end;C=C+C.';
    if pc,for j=1:numel(levelsA),if ~isempty(levelsA{j}),An=An+levelsA{j};end;end;An=An+An.';end
end
profile.total_seconds=toc(allclock);
    function flush()
        if nc==0,return;end
        ii=vertcat(buf{1:nc,1});jj=vertcat(buf{1:nc,2});Hc=sparse(ii,jj,vertcat(buf{1:nc,3}),T.n,T.n);
        if pc,Ha=sparse(ii,jj,vertcat(buf{1:nc,4}),T.n,T.n);end
        j0=1;
        while j0<=numel(levelsC)&&~isempty(levelsC{j0})
            Hc=levelsC{j0}+Hc;levelsC{j0}=[];
            if pc,Ha=levelsA{j0}+Ha;levelsA{j0}=[];end
            j0=j0+1;
        end
        levelsC{j0}=Hc;if pc,levelsA{j0}=Ha;end
        buf=cell(size(buf));nc=0;nt=0;
    end
end
function A=dense(Q,k,sig,o)
n=size(Q.xyz,1);N=size(Q.B{1},2);A=complex(zeros(N));z=o.block_points;
for a=1:z:n
    ia=a:min(n,a+z-1);[l,I]=tile(Q,ia);
    for b=a:z:n
        ib=b:min(n,b+z-1);[r,J]=tile(Q,ib);H=block(l,r,mom3d_green(l.x,r.x,k,sig,o),k);
        A(I,J)=A(I,J)+H;if a~=b,A(J,I)=A(J,I)+H.';end
    end
end
end
function [s,cols]=tile(Q,ix)
t=Q.B{4}(ix,:);for d=1:3,t=spones(t)+spones(Q.B{d}(ix,:));end
cols=find(any(t,1));s.x=Q.xyz(ix,:);for d=1:4,s.B{d}=Q.B{d}(ix,cols);end
end
function y=ordered_pre(L,U,P,ix,back,x)
y=U\(L\(P*x(ix)));y=y(back);
end
function y=point_direct(x,v,k,sig,o)
n=size(x,1);y=complex(zeros(size(v)));z=o.block_points;
for i=1:z:n,ix=i:min(i+z-1,n);for j=1:z:n,jx=j:min(j+z-1,n);y(ix,:)=y(ix,:)+mom3d_green(x(ix,:),x(jx,:),k,sig,o)*v(jx,:);end,end
end
function ind=indicator(P,T,x,src,phys,k,sig,eta,o,fast)
% Test the old current against a richer space; an indicator, not an upper bound.
base_orders=integration_orders(P,o);PP=increment_local_rules(P,base_orders,1,inf);
for e=1:numel(P),PP{e}=raise_order(PP{e},13);end
oi=o;oi.q=o.q+1;oi.near_q=o.near_q+1;oi.self_q=o.self_q+1;
TT=topology(PP);check_work(PP,TT,oi,true);xx=zeros(TT.n,1);
for e=1:numel(P)
    a=T.loc{e};b=TT.loc{e};[ok,ix]=ismember(a.spec,b.spec,'rows');assert(all(ok));xx(b.id(ix))=x(a.id);
end
Q=cloud(PP,TT,oi);rhs1=rhs(Q,src,phys,sig);C=corrections(PP,TT,Q,k,sig,oi);
if isempty(fast),fun=@(v)point_direct(Q.xyz,v,k,sig,o);else,[fun,~]=fast(Q.xyz,k,sig,o);end
r=rhs1-mom3d_current_product(Q.B,fun,C,xx,k,1i*sig*k*eta);
deg=accumarray(cell2mat(cellfun(@(l)l.id(:),TT.loc(:),'UniformOutput',false)),1,[TT.n 1]);ind.value=zeros(numel(P),1);ind.xyz_m=zeros(numel(P),3);ind.member=cell(numel(P),1);
edges=T.edges;normals=zeros(numel(P),4,3);
for e=1:numel(P)
    ids=TT.loc{e}.id;ind.value(e)=sqrt(sum(abs(r(ids)).^2./deg(ids)))/max(norm(rhs1),realmin);
    z=mom3d_geometry('eval',P{e},0,0);ind.xyz_m(e,:)=z{1};ind.member{e}=P{e}.owner;
    [u,v,~]=rule(P{e}.g+2);tr=mom3d_geometry('chart',P{e},u,v);disc=mom3d_geometry('eval',P{e},u,v);
    uv=base_orders.uv(e,:);ind.phase_rate_rad_per_order(e,1)=k*sqrt(max([sum(disc{2}.^2,2)/uv(1)^2;sum(disc{3}.^2,2)/uv(2)^2]));
    ind.chart_error_lambda(e,1)=max(sqrt(sum((disc{1}-tr).^2,2)))*k/(2*pi);
    ind.chart_known(e,1)=isfield(P{e},'chart');ind.open_rim(e,1)=any(edges.count(edges.id(e,:))==1);
    ind.legendre_tail(e,1)=tail(T.loc{e},x);v0=mom3d_geometry('eval',P{e},[0;1;0;-1],[-1;0;1;0]);
    n=cross(v0{2},v0{3},2);normals(e,:,:)=reshape(n./sqrt(sum(n.^2,2)),1,4,3);
end
nn=reshape(normals,[],3);ang=acosd(min(1,abs(sum(nn.*nn(edges.first(edges.id(:)),:),2))));
ea=accumarray(edges.id(:),ang,[],@max);ind.crease_deg=max(reshape(ea(edges.id(:)),size(edges.id)),[],2);
ind.kind='enriched_weak_residual_not_a_bound';ind.patch_id=(1:numel(P)).';
end
function f=tail(b,x)
% Pull back each current component to ordinary Legendre polynomials for a
% reference-square L2 tail diagnostic. It is not a Sobolev regularity bound.
p=b.p;if p<2,f=NaN;return;end
A=zeros(p+1,p,2);for j=1:numel(b.id)
    ax=b.spec(j,1);l=b.spec(j,2);t=b.spec(j,3)+1;a=x(b.id(j))*b.sign(j);
    if l<2,A(1,t,ax)=A(1,t,ax)+a/2;A(2,t,ax)=A(2,t,ax)+(2*l-1)*a/2;
    else,A(l+1,t,ax)=A(l+1,t,ax)+a;A(l-1,t,ax)=A(l-1,t,ax)-a;end
end
[i,j]=ndgrid(0:p,0:p-1);
uv=patch_orders(b);total=0;last=0;
for ax=1:2
    z=abs(A(:,:,ax)).^2.*4./((2*i+1).*(2*j+1));total=total+sum(z(:));
    last=last+sum(z(i==uv(ax)|j==uv(3-ax)-1));
end
f=sqrt(last/max(total,realmin));
end
function q=effective_far_order(s)
q=max(s.options.near_q,s.options.basis_order+2);
if isfield(s.options,'far_q')&&s.options.far_q>0,q=s.options.far_q;end
q=max(q,1+max(cellfun(@(p)p.p,s.patches)));
end
function out=observe(s,t,op,override)
q=effective_far_order(s);if nargin>3&&override>0,q=max(override,1+max(cellfun(@(p)p.p,s.patches)));end
[a,b,w]=rule(q);nq=numel(w);nf=numel(s.patches);curr=strcmp(op,'currents');budget=s.options.memory_limit_mb*2^20;
if curr
    assert(80*nf*nq<.75*budget,'Requested current samples exceed the configured RAM budget.');
    out=struct('xyz_m',zeros(nf*nq,3),'J_xyz',complex(zeros(nf*nq,3)),'dS_m2',zeros(nf*nq,1));u=[];
else
    u=t.direction_xyz;assert(size(u,2)==3&&all(isfinite(u(:)))&&all(abs(sqrt(sum(u.^2,2))-1)<1e-8),'Expected unit observation directions.');
    E=complex(zeros(size(u)));
end
% The radiation integral needs weighted current samples, not a second sparse system.
batch=max(1,min(ceil(45000/nq),floor(.15*budget/(nq*1100))));
for first=1:batch:nf
    last=min(nf,first+batch-1);n=(last-first+1)*nq;x=zeros(n,3);v=complex(zeros(n,3));area=zeros(n,1);
    for j=first:last
        z=local(s.patches{j},s.topology.loc{j},a,b,w);rr=(j-first)*nq+(1:nq);x(rr,:)=z.x;area(rr)=z.jac.*w;
        I=s.x(z.id);for d=1:3,v(rr,d)=z.B{d}*I;end
    end
    if curr,ix=(first-1)*nq+(1:n);out.xyz_m(ix,:)=x;out.J_xyz(ix,:)=v./area;out.dS_m2(ix)=area;continue;end
    for i=1:32:size(u,1)
        ix=i:min(i+31,size(u,1));E(ix,:)=E(ix,:)+exp(1i*s.sig*s.k*u(ix,:)*x.')*v;
    end
end
if ~curr,E=(-1i*s.sig*s.k*s.eta/(4*pi))*(E-u.*sum(E.*u,2));out=struct('E_far_xyz',E,'H_far_xyz',cross(u,E,2)/s.eta,'quadrature',q);end
end
